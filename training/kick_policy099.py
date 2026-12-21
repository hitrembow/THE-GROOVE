"""Complementary mask-level kick evidence. Thresholds only from 098 calibration.
The House/909 evaluation is a reused diagnostic, not new independent evidence."""
import json,sys
from pathlib import Path
import numpy as np
from scipy import fft
from family099 import N,H,B,CTX,D,C,M,win
def context(a):
 n=a.shape[1];t=(n+H-1)//H+1;pad=np.pad(a,((0,0),(N//2,N//2+H)))
 f=np.lib.stride_tricks.sliding_window_view(pad,N,axis=1)[:,::H,:][:,:t]
 p=(abs(fft.rfft(f*win,axis=-1))**2).mean(0)@M
 e=p.sum(-1,keepdims=True)
 u=np.clip(np.arange(t)[:,None]+np.array(CTX),0,t-1);z=p[u];ze=e[u]
 x=np.concatenate([np.log(np.maximum(z/(ze+1e-12),1e-7)),np.log(np.maximum(ze/(ze.max(1,keepdims=True)+1e-12),1e-7))],-1).reshape(t,D)
 return x,p
def predict(m,x):
 h=np.maximum((x-m['mean'])/m['scale']@m['w1']+m['b1'],0);z=np.maximum(h@m['w2']+m['b2'],0);v=(z@m['w3']+m['b3']).reshape(-1,B,C);v-=v.max(-1,keepdims=True);q=np.exp(v);return q/q.sum(-1,keepdims=True)
def score(m,a):
 x,p=context(a);q=predict(m,x)[:,:,0];e=p.sum(1);masses=(q*p).sum(1)/np.maximum(e,1e-12)
 # avoid silence and decays with negligible signal energy.
 active=e>e.max()*.002
 return np.where(active,masses,0),e
def summary(q,t,strong):
 local=np.flatnonzero((q>=t)&(q>=np.r_[-1,q[:-1]])&(q>np.r_[q[1:],-1]))
 kept=[]
 for i in local[np.argsort(-q[local])]:
  if all(abs(i-j)>=10 for j in kept):kept.append(i)
 return bool(q.max()>=strong or len(kept)>=2)
def run(base):
 out=base/'research099';m=dict(np.load(out/'model.npz'));cache={}
 for s in (1,3):
  z=np.load(base/'research098'/f'waves{s}.npz');g=json.load(open(base/'research098'/f'truth{s}.json'))
  data=[]
  for i,r in enumerate(g['truth']):
   q,e=score(m,z[str(i)]);data.append(q)
  cache[s]=(data,g)
  print('processed',s,len(data),flush=True)
 def metric(s,t,hi):
  data,g=cache[s];pos=sum(bool(r) for r in g['truth']);neg=len(data)-pos;tp=fp=0;by={}
  for q,r,md in zip(data,g['truth'],g['meta']):
   a=summary(q,t,hi);tp+=bool(r) and a;fp+=not r and a
   row=by.setdefault(md['kind'],[0,0]);row[0]+=1;row[1]+=a
  return {'positives':pos,'negatives':neg,'tp':tp,'fp':fp,'sensitivity':tp/max(1,pos),'specificity':1-fp/max(1,neg),'admitted_by_kind':by}
 best=None
 for t in np.arange(.15,.81,.05):
  for hi in np.arange(max(.4,t),.991,.05):
   r=metric(1,t,hi);obj=r['sensitivity']-1.6*(1-r['specificity'])
   if best is None or obj>best[0]:best=(obj,float(t),float(hi),r)
 r={'threshold':best[1],'strong':best[2],'calibration':best[3],'reserved_diagnostic':metric(3,best[1],best[2])}
 json.dump(r,open(out/'kick_policy.json','w'),indent=2);print(r,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
