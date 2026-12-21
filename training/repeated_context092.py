"""Repeated-event neighbour consensus experiment using true recorded shots.
Evaluation sequences contain shared source recordings, variable gains, and overlaps.
Do not confuse known event-aligned labels with automatic transient detection.
"""
import sys,json
from pathlib import Path
import numpy as np
from scipy import signal
from sklearn.metrics import precision_recall_fscore_support
import recognition092 as r
root=Path(sys.argv[2]);rng=np.random.default_rng(92101)
rows,_=r.catalogue(sys.argv[1]);r.split_rows(rows);pools=r.load_pools(rows);m=np.load(root/'model.npz');s=np.load(root/'specialist.npz');weights=np.array(json.load(open(root/'ensemble.json'))['weights']);thresholds=np.array(json.load(open(root/'ensemble.json'))['threshold'])
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-25,25)))
def predict(x,m):
 a=(x-m['mean'])/m['scale'];h=np.maximum(0,a@m['w1']+m['b1']);z=np.maximum(0,h@m['w2']+m['b2']);p=sigmoid(z@m['w3']+m['b3']);return p,z
# Temporally repeated sources, real attacks (no synthetic instruments).
def sequence(sp):
 kinds=rng.choice(np.arange(12),size=3,replace=False);sources=[pools[sp][k][rng.integers(len(pools[sp][k]))] for k in kinds];n=24;X=np.zeros((n,2,r.L),np.float32);Y=np.zeros((n,15),np.float32)
 for i in range(n):
  k=int(rng.integers(3));X[i]=sources[k][rng.integers(len(sources[k]))];Y[i,kinds[k]]=1
  if rng.random()<.48:
   k2=int(rng.choice([z for z in range(3) if z!=k]));off=int(rng.integers(0,500));X[i,:,off:]+=sources[k2][rng.integers(len(sources[k2]))][:,:r.L-off]*10**(rng.uniform(-13,2)/20);Y[i,kinds[k2]]=1
  if rng.random()<.35:
   end=int(rng.uniform(.065,.30)*r.SR);X[i,:,end:]=0;X[i,:,end-80:end]*=np.linspace(1.,0.,80)
  X[i]/=max(np.sqrt(np.mean(X[i,:,:2205]**2)),1e-5)
 F=r.features(X);a,z=predict(F,m);b,_=predict(F,s);p=a*weights[:,1]+b[:,:15]*weights[:,2];p/=np.maximum(weights[:,1]+weights[:,2],1e-9); z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9);sim=z@z.T;np.fill_diagonal(sim,0)
 return Y,p,sim
# Restrict selection to validation; test is not used to select smoothing strength.
V=[sequence(1) for _ in range(280)];T=[sequence(2) for _ in range(400)]
def apply(seq,th,strength):
 y,p,s=seq;w=np.maximum(s-th,0)**2;neighbor=w@p/np.maximum(w.sum(1,keepdims=True),1e-8);amount=np.where(w.sum(1,keepdims=True)>0,strength,0);new=p*(1-amount)+neighbor*amount;return y,new
# Recalibrate thresholds per class only using validation sequences, not test.
def cal(y,p):
 a=[];f=[]
 for k in range(12):
  scores=[]
  for t in np.arange(.15,.86,.025):
   tp=np.sum((p[:,k]>=t)&(y[:,k]>0));fp=np.sum((p[:,k]>=t)&(y[:,k]==0));fn=np.sum((p[:,k]<t)&(y[:,k]>0));scores.append((2*tp/(2*tp+fp+fn+1e-9),t))
  z,t=max(scores);f.append(z);a.append(t)
 return np.array(f),np.array(a)
best=None
for th in [.75,.8,.85,.9,.95]:
 for strength in [0,.15,.3,.5,.7]:
  yy,pp=zip(*(apply(seq,th,strength) for seq in V));f,t=cal(np.concatenate(yy),np.concatenate(pp));score=np.mean(f);print(th,strength,round(score,4),np.round(f[:8],3),flush=True)
  if best is None or score>best[0]:best=(score,th,strength,t)
def evaluate(th,strength,t):
 y,p=zip(*(apply(seq,th,strength) for seq in T));a,b,c,d=precision_recall_fscore_support(np.concatenate(y)[:,:12],np.concatenate(p)[:,:12]>=t,average=None,zero_division=0);return {'f1':c.tolist(),'macro_f1':float(np.mean(c))}
_,th,strength,t=best;yy,pp=zip(*(apply(seq,0,0) for seq in V));f,baseline=cal(np.concatenate(yy),np.concatenate(pp));metrics={'baseline':evaluate(0,0,baseline),'neighbours':evaluate(th,strength,t),'cosine_threshold':th,'strength':strength,'classification_unit':'aligned repeated actual events from three recorded sources, some overlapping; not full detection'};(root/'repeated_metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
