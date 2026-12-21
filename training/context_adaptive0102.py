"""Learn a confidence calibration from complete arranged sequences. Uses
actual learned rhythm and known stem events, not quantization of user audio.
No test split used. Inputs are probability context, preserving acoustic veto."""
from adaptive0102 import *
from train_adaptive0102 import Model,save
from scipy.special import expit
from scipy.ndimage import maximum_filter1d,uniform_filter1d
def relative(x):
 q=x.astype('f4',copy=True).reshape(-1,8,2,33);q[:,:,:,:32]-=q[:,:,:,32:33];return q.reshape(-1,528)
def models():
 a=np.load(OUT/'onsets_final.npz');b=np.load(OUT/'onsets_relative.npz')
 return Model(528,128,72,6,a),Model(528,128,64,6,b),b['blend']
def prediction(x,mods):
 a,b,blend=mods;p=a.probs(a.norm(x));q=b.probs(b.norm(relative(x)))
 # Raw kick head retained (stronger compiled calibration); remaining
 # families use per-class validation-selected blend.
 w=blend.copy();w[0]=0
 return (p*(1-w)+q*w).astype('f4')
def ctx(p):
 n=len(p);ix=np.arange(n);part=[p,maximum_filter1d(p,5,axis=0,mode='nearest'),uniform_filter1d(p,11,axis=0,mode='nearest'),uniform_filter1d(p,39,axis=0,mode='nearest')]
 # Context from surrounding onset activity at ~1/16, 1/8, 1/4 over training
 # tempi. Max windows tolerate swing and timing, no forced grid assignment.
 local=maximum_filter1d(p,7,axis=0,mode='nearest')
 for d in (-90,-46,-23,23,46,90):part.append(local[np.clip(ix+d,0,n-1)])
 for v in (p.mean(0),p.max(0),np.sqrt(np.mean(p*p,axis=0))):part.append(np.broadcast_to(v,p.shape))
 return np.concatenate(part,axis=1).astype('f4')
def eval_p(p,lengths,truth):
 starts=np.r_[0,np.cumsum(lengths)];out={};th=[];gaps=[]
 for k in range(6):
    best=None
    for t in np.arange(.15,.86,.10):
     for gap in (3,5,8):
      total=np.zeros(3,'i8');err=[];absents=0
      for i,r in enumerate(truth):
       pp=peaks(p[starts[i]:starts[i+1],k],t,gap);m,e=match(pp,r[k]);total+=m;err.extend(e);absents+=not r[k] and len(pp)>0
      q=stats(total,err);q.update(threshold=float(t),gap=gap,absents=int(absents))
      if best is None or q['f1']>best['f1']:best=q
    out[NAMES[k]]=best;th.append(best['threshold']);gaps.append(best['gap'])
 return {'macro_f1':float(np.mean([x['f1'] for x in out.values()])),'families':out},th,gaps
def main():
 mods=models();P,R=pools();arr=Arranger(P[0],R[0],102306);xs=[];ys=[];count=360
 for i in range(count):
    m,a,r,b=arr.make(i);x,y=features_and_labels(m,r);p=prediction(x,mods);xs.append(ctx(p));ys.append(y)
    if i%100==0:print('context renders',i,flush=True)
 X=np.concatenate(xs);Y=np.concatenate(ys);v=np.load(OUT/'cal_onsets.npz');lengths=v['lengths'];truth=json.load(open(OUT/'cal_truth.json'))['refs'];p0=prediction(v['X'],mods)
 i=np.r_[0,np.cumsum(lengths)];V=np.concatenate([ctx(p0[i[j]:i[j+1]]) for j in range(len(lengths))])
 model=Model(X.shape[1],64,32,6);model.mean=X.mean(0);model.scale=np.maximum(X.std(0),.035);X=model.norm(X);V=model.norm(V)
 rng=np.random.default_rng(20261222);w=np.clip((1-Y.mean(0))/np.maximum(Y.mean(0),.005)*.75,2.,14.)
 best=None;report=[];b0=eval_p(p0,lengths,truth)[0];print('context acoustic baseline',b0['macro_f1'],flush=True)
 for ep in range(10):
    o=rng.permutation(len(X))
    for j in range(0,len(o),512):
      ids=o[j:j+512];x=X[ids];a=Y[ids];h,z,l=model.forward(x);p=expit(l);g=(p-a)*(1+(w-1)*a)/len(a);model.update(x,h,z,g,.001)
    q=model.probs(V);q=np.where(p0>=.07,q,0);p=.5*p0+.5*q;r,th,gaps=eval_p(p,lengths,truth);report.append(r);print('context epoch',ep+1,r['macro_f1'],flush=True)
    if best is None or r['macro_f1']>best[0]:best=(r['macro_f1'],ep+1,model.state())
 model=Model(X.shape[1],64,32,6,best[2]);q=np.where(p0>=.07,model.probs(V),0);choices=[0.,.25,.5,.75];results=[eval_p((1-c)*p0+c*q,lengths,truth)[0] for c in choices];blend=[];threshold=[];gap=[];metrics={}
 for k,name in enumerate(NAMES[:6]):
    idx=max(range(len(choices)),key=lambda i:results[i]['families'][name]['f1']);r=results[idx]['families'][name];blend.append(choices[idx]);threshold.append(r['threshold']);gap.append(r['gap']);metrics[name]=r
 save({**best[2],'blend':blend,'threshold':threshold,'gap':gap},'onsets_context.npz')
 json.dump({'training_mixes':count,'epoch':best[1],'baseline':b0,'macro':float(np.mean([x['f1'] for x in metrics.values()])),'families':metrics,'blend':blend,'reports':report},open(OUT/'context_metrics.json','w'),indent=2);print('context chosen',blend,flush=True)
if __name__=='__main__':main()
