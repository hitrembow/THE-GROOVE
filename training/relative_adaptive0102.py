"""Alternative gain-relative onset head; compare on calibration, never final."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import expit
from train_adaptive0102 import Model,save,onset_eval,OUT,NAMES
from handdrum096 import peaks,match,stats
rng=np.random.default_rng(102005)
def relative(x):
    q=x.astype('f4',copy=True).reshape(-1,8,2,33)
    q[:,:,:,:32]-=q[:,:,:,32:33]
    return q.reshape(-1,528)
def evaluate_probs(p,lengths,truth):
 starts=np.r_[0,np.cumsum(lengths)];out={};thr=[];gap=[]
 for k in range(6):
  best=None
  for t in np.arange(.15,.86,.10):
   for g in (3,5,8):
    total=np.zeros(3,'i8');err=[]
    for i,r in enumerate(truth):
     q=peaks(p[starts[i]:starts[i+1],k],t,g);m,e=match(q,r[k]);total+=m;err.extend(e)
    a=stats(total,err);a.update(threshold=float(t),gap=g)
    if best is None or a['f1']>best['f1']:best=a
  out[NAMES[k]]=best;thr.append(best['threshold']);gap.append(best['gap'])
 return {'macro_f1':float(np.mean([x['f1'] for x in out.values()])),'families':out},thr,gap
a=np.load(OUT/'train_onsets.npz');b=np.load(OUT/'hard_onsets.npz');v=np.load(OUT/'cal_onsets.npz')
# retain mixture of the original and targeted difficult arrangements
ix=rng.choice(len(a['X']),200000,replace=False);X=np.concatenate([relative(a['X'][ix]),relative(b['X'])])
Y=np.concatenate([a['Y'][ix],b['Y']]).astype('f4');V=relative(v['X']);truth=json.load(open(OUT/'cal_truth.json'))['refs']
model=Model(528,128,64,6);model.mean=X.mean(0);model.scale=np.maximum(X.std(0),.25);X=model.norm(X);V=model.norm(V)
w=np.clip((1-Y.mean(0))/np.maximum(Y.mean(0),.005)*.75,2,12).astype('f4')
raw=np.load(OUT/'onsets_final.npz');primary=Model(528,128,72,6,raw);p0=primary.probs(primary.norm(v['X']))
best=None;rep=[]
for ep in range(10):
 order=rng.permutation(len(X))
 for i in range(0,len(order),512):
  ids=order[i:i+512];x=X[ids];a=Y[ids];h,z,l=model.forward(x);p=expit(l)
  g=(p-a)*(1+(w-1)*a)*(.75+1.6*np.abs(p-a)**1.5)/len(a);model.update(x,h,z,g,.0012 if ep<5 else .00065)
 p1=model.probs(V);q,th,gaps=evaluate_probs(.5*p0+.5*p1,v['lengths'],truth)
 rep.append(q);print('relative',ep+1,q['macro_f1'],[round(x['f1'],3) for x in q['families'].values()],flush=True)
 if best is None or q['macro_f1']>best[0]:best=(q['macro_f1'],ep+1,model.state(),q,th,gaps)
m=best[2];model=Model(528,128,64,6,m);p1=model.probs(V)
# Per-family blend selected on calibration only; no test usage.
choices=[0.,.25,.5,.75,1.];allmetrics=[evaluate_probs((1-c)*p0+c*p1,v['lengths'],truth)[0] for c in choices]
blend=[];th=[];gap=[];metrics={}
for name in NAMES[:6]:
 i=max(range(len(choices)),key=lambda i:allmetrics[i]['families'][name]['f1'])
 a=allmetrics[i]['families'][name];blend.append(choices[i]);th.append(a['threshold']);gap.append(a['gap']);metrics[name]=a
save({**m,'threshold':th,'gap':gap,'blend':blend},'onsets_relative.npz')
q={'epoch':best[1],'calibration':{'macro_f1':float(np.mean([x['f1'] for x in metrics.values()])),'families':metrics},'blend':blend,'epochs':rep}
json.dump(q,open(OUT/'relative_metrics.json','w'),indent=2);print(q['calibration'],blend,flush=True)
