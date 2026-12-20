"""Learn spectral masks only from mixtures of real authorized audio event windows."""
import numpy as np,json
from train_real import ROOT,OUT,SR,L,NAMES,C
from sklearn.metrics import mean_squared_error
data=np.load(OUT/'bank.npz');waves=data['waves'];labs=data['labels'];split=data['splits'];files=data['files']
rng=np.random.default_rng(73831)
N=2048;H=512;B=24;C=9;D=72;K=96;J=64;O=B*C
edges=np.geomspace(35,22050,B+1);bins=np.clip(np.searchsorted(edges,np.arange(N//2+1)*SR/N,side='right')-1,0,B-1)
M=np.eye(B,dtype=np.float32)[bins];win=np.hanning(N).astype(np.float32)
pools={}
for s in range(3):
 for c in range(C):
  ff=np.unique(files[(split==s)&(labs==c)])
  pools[s,c]=[np.where(files==i)[0] for i in ff]
def examples(s,num):
 X=np.empty((num,D),np.float32);Y=np.empty((num,B,C),np.float32);W=np.empty((num,B),np.float32)
 for start in range(0,num,96):
  m=min(96,num-start);a=np.zeros((m,C,N+2*H),np.float32)
  for i in range(m):
   count=rng.choice([1,2,3],p=[.38,.47,.15])
   for c in rng.choice(C,count,replace=False):
    f=pools[s,c][rng.integers(len(pools[s,c]))];x=waves[f[rng.integers(len(f))]]
    # Real excerpts at different positions relative to the attack/body.
    off=int(rng.integers(-1000,5000));left=max(0,-off);pos=max(0,off);n=min(len(x)-pos,N+2*H-left)
    if n<=0:continue
    a[i,c,left:left+n]=x[pos:pos+n]*10**rng.uniform(-1,.1)
  frames=np.stack([a[...,u*H:u*H+N]*win for u in range(3)],axis=2)
  F=np.fft.rfft(frames,axis=-1).astype(np.complex64)
  mix=F.sum(axis=1);bp=(np.abs(mix)**2) @ M
  X[start:start+m]=np.log(np.maximum(bp/(bp.sum(axis=-1,keepdims=True)+1e-12),1e-7)).reshape(m,-1)
  power=(np.abs(F[:,:,1,:])**2)@M
  Y[start:start+m]=power.transpose(0,2,1)/(power.sum(axis=1)[:,:,None]+1.e-12)
  weights=np.sqrt(power.sum(axis=1));weights/=weights.sum(axis=1,keepdims=True)+1e-12;W[start:start+m]=weights
 return X,Y,W
tr=examples(0,22000);va=examples(1,3500);te=examples(2,4000)
mu=tr[0].mean(0);sd=np.maximum(tr[0].std(0),.35)
P=[(rng.standard_normal((D,K))*np.sqrt(2/D)).astype(np.float32),np.zeros(K,np.float32),(rng.standard_normal((K,J))*np.sqrt(2/K)).astype(np.float32),np.zeros(J,np.float32),(rng.standard_normal((J,O))*np.sqrt(1/J)).astype(np.float32),np.zeros(O,np.float32)]
def fwd(x):
 z=(x-mu)/sd; h=np.maximum(z@P[0]+P[1],0);j=np.maximum(h@P[2]+P[3],0);v=(j@P[4]+P[5]).reshape(len(x),B,C);v-=v.max(-1,keepdims=True);p=np.exp(v);p/=p.sum(-1,keepdims=True);return z,h,j,p
def score(d):
 p=fwd(d[0])[-1];return float(-(d[1]*np.log(p+1e-8)*d[2][:,:,None]).sum((1,2)).mean())
mom=[np.zeros_like(p) for p in P];vel=[np.zeros_like(p) for p in P];t=0;best=(1e9,None,0)
for epoch in range(17):
 for ids in np.array_split(rng.permutation(len(tr[0])),int(np.ceil(len(tr[0])/192))):
  x=tr[0][ids];y=tr[1][ids];w=tr[2][ids];z,h,j,p=fwd(x);g=((p-y)*w[:,:,None]/len(x)).reshape(len(x),O)
  grad4=j.T@g;grad5=g.sum(0);gj=(g@P[4].T)*(j>0);grad2=h.T@gj;grad3=gj.sum(0);gh=(gj@P[2].T)*(h>0);grad0=z.T@gh;grad1=gh.sum(0);grads=[grad0,grad1,grad2,grad3,grad4,grad5];t+=1
  for k,gr in enumerate(grads):
   mom[k]=.9*mom[k]+.1*gr;vel[k]=.999*vel[k]+.001*gr*gr
   P[k]-=.0014*(mom[k]/(1-.9**t))/(np.sqrt(vel[k]/(1-.999**t))+1e-8)
 loss=score(va)
 if loss<best[0]:best=(loss,[p.copy() for p in P],epoch+1)
 if epoch%4==0:print('mask',epoch+1,loss,flush=True)
P=best[1];m={'train_windows':22000,'validation_windows':3500,'test_windows':4000,'best_epoch':best[2],'heldout_weighted_cross_entropy':score(te),'uniform_baseline_cross_entropy':float(np.log(C)),'note':'Known mixtures from distinct held-out audio source groups; class labels weak. Mask score is not audible quality or proof of isolation on real mixed loops; experimental only. No kick class.'};(OUT/'mask_metrics.json').write_text(json.dumps(m,indent=2));print(m,flush=True)
def arr(name,x):
 f=np.asarray(x).ravel()
 return f'inline constexpr float {name}[{len(f)}]={{\n'+',\n'.join(','.join(format(float(v),'.8g')+('f' if '.' in format(float(v),'.8g') or 'e' in format(float(v),'.8g') else '.0f') for v in f[i:i+12]) for i in range(0,len(f),12))+'\n};\n'
s='// Spectral mask model trained from authorized real percussion events; no synthesized source sounds.\n#pragma once\nnamespace groove { namespace real_mask_model {\n'
s+=f'inline constexpr int B={B},C={C},D={D},K={K},J={J},O={O};\n'
for name,a in zip(['mean','scale','w1','b1','w2','b2','w3','b3'],[mu,sd]+P):s+=arr(name,a)
(ROOT/'src'/'RealMaskModel.h').write_text(s+'}}\n')
