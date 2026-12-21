"""Balanced multi-label onset and mask heads; dynamic hard-example mining.
Calibration chooses all thresholds/epochs; final set is not used to train."""
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.special import expit
from handdrum096 import peaks,match,stats
from family099 import NAMES
BASE=Path(sys.argv[1]).resolve();OUT=BASE/'research0102'
rng=np.random.default_rng(20261224)
def save(o,p):np.savez(OUT/p,**o)
class Model:
 def __init__(self,D,K,J,O,old=None):
  if old is None:
   self.mean=None;self.scale=None
   self.p=[(rng.standard_normal((a,b))*np.sqrt(2/a)).astype('f4') for a,b in [(D,K),(K,J),(J,O)]]+[np.zeros(z,'f4') for z in (K,J,O)]
  else:
   self.mean=old['mean'];self.scale=old['scale'];self.p=[old[k].copy() for k in ('w1','w2','w3','b1','b2','b3')]
  self.mm=[np.zeros_like(p) for p in self.p];self.vv=[np.zeros_like(p) for p in self.p];self.step=0
 def norm(self,x):return np.clip((x.astype('f4')-self.mean)/self.scale,-20,20)
 def forward(self,x):
  w1,w2,w3,b1,b2,b3=self.p;h=np.maximum(x@w1+b1,0);z=np.maximum(h@w2+b2,0);return h,z,z@w3+b3
 def update(self,x,h,z,g,lr):
  w1,w2,w3,b1,b2,b3=self.p;dz=(g@w3.T)*(z>0);dh=(dz@w2.T)*(h>0);gs=[x.T@dh,h.T@dz,z.T@g,dh.sum(0),dz.sum(0),g.sum(0)]
  self.step+=1
  for k,(v,d) in enumerate(zip(self.p,gs)):
   self.mm[k]=.9*self.mm[k]+.1*d;self.vv[k]=.999*self.vv[k]+.001*d*d;v-=lr*(self.mm[k]/(1-.9**self.step))/(np.sqrt(self.vv[k]/(1-.999**self.step))+1e-7)
 def state(self):return dict(zip(('w1','w2','w3','b1','b2','b3','mean','scale'),[a.copy() for a in self.p]+[self.mean.copy(),self.scale.copy()]))
 def probs(self,x,mask=False):
  out=[]
  for i in range(0,len(x),1024):
   z=self.forward(x[i:i+1024])[-1]
   if mask:
    z=z.reshape(-1,64,7);z-=z.max(-1,keepdims=True);p=np.exp(z);p/=p.sum(-1,keepdims=True)
   else:p=expit(z)
   out.append(p)
  return np.concatenate(out)
def onset_eval(model,X,lengths,truth,thresholds=None,find=True):
 p=model.probs(X);starts=np.r_[0,np.cumsum(lengths)];out={};th=[];gaps=[]
 for k in range(6):
  best=None
  for t,gap in ((t,g) for t in np.arange(.15,.86,.10) for g in (3,5,8)) if find else [thresholds[k]]:
   total=np.zeros(3,'i8');err=[];absents=0
   for i,r in enumerate(truth):
    q=peaks(p[starts[i]:starts[i+1],k],t,gap);m,e=match(q,r[k]);total+=m;err.extend(e);absents+=not r[k] and len(q)>0
   s=stats(total,err);s['negative_loops_with_markers']=int(absents);s['threshold']=float(t);s['gap']=int(gap)
   if best is None or s['f1']>best['f1']:best=s
  out[NAMES[k]]=best;th.append(best['threshold']);gaps.append(best['gap'])
 return {'macro_f1':float(np.mean([v['f1'] for v in out.values()])), 'families':out},th,gaps
def train_onsets():
 tr=np.load(OUT/'train_onsets.npz');va=np.load(OUT/'cal_onsets.npz')
 X=tr['X'];Y=tr['Y'].astype('f4');V=va['X'];VL=va['lengths'];truth=json.load(open(OUT/'cal_truth.json'))['refs']
 model=Model(528,128,72,6);model.mean=X.mean(0,dtype='f4');model.scale=np.maximum(X.std(0,dtype='f4'),.25)
 X=model.norm(X);V=model.norm(V)
 best=None;report=[];hard_pairs=[]
 # Preserve naturally occurring non-target negatives. Positive class balance
 # per output; upweight difficult frames only after warmup.
 w=np.clip((1-Y.mean(0))/np.maximum(Y.mean(0),.005)*.75,2.,12.).astype('f4')
 for ep in range(13):
  order=rng.permutation(len(X))
  for i in range(0,len(order),512):
   ids=order[i:i+512];x=X[ids];a=Y[ids];h,z,l=model.forward(x);p=expit(l)
   balance=1+(w-1)*a
   # hard mining based only on real assigned ground truths, clipped to avoid
   # amplifying uncertain labels disproportionately. No pseudo-labels.
   hard=1 if ep<4 else 0.65+2.2*np.abs(p-a)**1.5
   g=(p-a)*balance*hard/len(ids);model.update(x,h,z,g,.0012 if ep<8 else .00065)
  q,th,gaps=onset_eval(model,V,VL,truth);print('onset epoch',ep+1,q['macro_f1'],[round(v['f1'],3) for v in q['families'].values()],flush=True)
  report.append({'epoch':ep+1,**q})
  if best is None or q['macro_f1']>best[0]:best=(q['macro_f1'],ep+1,model.state(),q,th,gaps)
  if ep==3:save(model.state(),'onsets_warmup.npz')
 m=best[2];save({**m,'threshold':best[4],'gap':best[5]},'onsets_initial.npz')
 # Determine false activations on TRAIN frames and pick confuser pair based
 # on true concurrent classes; scores do not use final diagnostic.
 model=Model(528,128,72,6,m);p=model.probs(X)
 pos=Y>.45;err=p*(~pos);missing=(1-p)*pos
 confusion=err.T@pos.astype('f4')/np.maximum(np.sum(pos,axis=0)[None,:],1)
 np.fill_diagonal(confusion,0)
 # Target class with poor recall and confuser class creating FP, using
 # row and column conditional statistics plus missing mass.
 recall_err=missing.sum(0)/np.maximum(pos.sum(0),1)
 for k in np.argsort(-recall_err):
  j=int(np.argmax(confusion[k]));hard_pairs.append([int(k),j])
  j=int(np.argmax(confusion[:,k]));hard_pairs.append([int(j),int(k)])
 result={'epochs':report,'selected':best[1],'calibration':best[3],'hard_pairs':hard_pairs,'train_confusion':confusion.tolist(),'train_positive_miss_score':recall_err.tolist()}
 json.dump(result,open(OUT/'onset_initial_metrics.json','w'),indent=2);print('hard pairs',hard_pairs,flush=True)
def refine_onsets():
 a=np.load(OUT/'train_onsets.npz');b=np.load(OUT/'hard_onsets.npz');v=np.load(OUT/'cal_onsets.npz');m=np.load(OUT/'onsets_initial.npz')
 model=Model(528,128,72,6,m);X=model.norm(a['X']);Y=a['Y'].astype('f4');B=model.norm(b['X']);BY=b['Y'].astype('f4');V=model.norm(v['X']);truth=json.load(open(OUT/'cal_truth.json'))['refs']
 w=np.clip((1-Y.mean(0))/np.maximum(Y.mean(0),.005)*.75,2,12).astype('f4')
 q,th,gaps=onset_eval(model,V,v['lengths'],truth);best=(q['macro_f1'],0,model.state(),q,th,gaps);reports=[]
 for ep in range(8):
  ia=rng.permutation(len(X));ib=rng.permutation(len(B));length=max(len(ia)//384,len(ib)//128)
  for i in range(length):
   j=ia[np.arange(i*384,(i+1)*384)%len(ia)];k=ib[np.arange(i*128,(i+1)*128)%len(ib)];x=np.concatenate([X[j],B[k]]);a=np.concatenate([Y[j],BY[k]]);h,z,l=model.forward(x);p=expit(l)
   g=(p-a)*(1+(w-1)*a)*(.65+2*np.abs(p-a)**1.5)/len(a);model.update(x,h,z,g,.0005)
  q,th,gaps=onset_eval(model,V,v['lengths'],truth);reports.append(q);print('adaptive epoch',ep+1,q['macro_f1'],[round(v['f1'],3) for v in q['families'].values()],flush=True)
  if q['macro_f1']>best[0]:best=(q['macro_f1'],ep+1,model.state(),q,th,gaps)
 save({**best[2],'threshold':best[4],'gap':best[5]},'onsets_final.npz')
 json.dump({'selection_epoch':best[1],'calibration':best[3],'epochs':reports},open(OUT/'onset_refine_metrics.json','w'),indent=2)
def train_masks():
 old=np.load(BASE/'research0101/candidate.npz');model=Model(325,112,80,448,old)
 tr=[np.load(OUT/f'{k}_masks.npz') for k in ('train','hard')];v=np.load(OUT/'cal_masks.npz')
 # Old supervised examples replayed, plus partially labelled no-kick real tops
 # strictly kick-only gradients, never teach unknown source absence.
 historical=np.load(BASE/'research099/data0.npz');ids=rng.choice(len(historical['X']),20000,replace=False)
 X=np.concatenate([*[a['X'] for a in tr],historical['X'][ids]]);Y=np.concatenate([*[a['Y'] for a in tr],historical['Y'][ids]]);W=np.concatenate([*[a['W'] for a in tr],historical['W'][ids]])
 P=np.r_[np.zeros(len(X)-len(ids),bool),historical['partial'][ids]]
 X=model.norm(X);V=model.norm(v['X']);vy=v['Y'];vw=v['W'];n=len(X)
 def evaluate():
  p=model.probs(V,True);den=(vy*vw[:,:,None]).sum((0,1));err=(np.abs(p-vy)*vw[:,:,None]).sum((0,1))/np.maximum(den,1e-7)
  return {'relative_error':dict(zip(NAMES,err.tolist())),'macro':float(err[:6].mean()),'ce':float(np.mean(-(vy*np.log(p+1e-8)*vw[:,:,None]).sum((1,2))))}
 init=evaluate();best=(init['macro'],0,model.state(),init);reports=[]
 for ep in range(12):
  order=rng.permutation(n)
  for i in range(0,n,256):
   ids=order[i:i+256];x=X[ids];a=Y[ids];f=W[ids];p=P[ids];h,z,l=model.forward(x);l=l.reshape(-1,64,7);l-=l.max(-1,keepdims=True);q=np.exp(l);q/=q.sum(-1,keepdims=True)
   # Full distribution targets born from actual aligned isolated stems.
   # Balanced soft-label gradient and asymmetric hard leakage penalty.
   aw=a*np.array([1.,1.15,1.3,1.2,1.2,.9,.9],'f4');g=q*aw.sum(-1,keepdims=True)-aw
   cost=(a<.005).astype('f4')*np.array([1,1.2,1.3,1.2,1.2,1.,.5],'f4')
   g+=.16*q*(cost-(q*cost).sum(-1,keepdims=True))
   if p.any():
    d=q[p,:,0]-a[p,:,0];g[p]=-d[:,:,None]*q[p]/np.maximum(1-q[p,:,0,None],1e-6);g[p,:,0]=d
   g=(g*f[:,:,None]/len(ids)).reshape(-1,448);model.update(x,h,z,g,.0004 if ep<7 else .0002)
  r=evaluate();reports.append(r);print('mask epoch',ep+1,r,flush=True)
  if r['macro']<best[0]:best=(r['macro'],ep+1,model.state(),r)
 save(best[2],'masks_final.npz');json.dump({'base':init,'selected':best[1],'best':best[3],'epochs':reports},open(OUT/'mask_metrics.json','w'),indent=2)
if __name__=='__main__':
 mode=sys.argv[2];{'initial':train_onsets,'refine':refine_onsets,'mask':train_masks}[mode]()
