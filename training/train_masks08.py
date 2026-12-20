"""Contextual spectral masks, supervised by known mixtures of REAL recordings.
Mixtures contain only authorized source WAV excerpts, no generated drums.
"""
import numpy as np,json
from scipy import signal
from prepare_real08 import ROOT,OUT,NAMES,C,SR,W
data=np.load(OUT/'index.npz');waves=np.load(OUT/'waves.npy',mmap_mode='r')
labs=data['labels'];splits=data['splits'];files=data['files'];groups=data['groups']
rng=np.random.default_rng(81531)
N=2048;H=512;B=64;K=128;J=96;CTX=np.array([-4,-1,0,1,4]);T=5;L=N+8*H;D=T*(B+1);O=B*C
edges=np.r_[np.linspace(0,350,17),np.geomspace(350,22050,49)[1:]];bins=np.clip(np.searchsorted(edges,np.arange(N//2+1)*SR/N,side='right')-1,0,B-1)
M=np.eye(B,dtype=np.float32)[bins];win=np.hanning(N).astype(np.float32)
pools={}
for s in range(3):
 for c in range(C):
  ids=np.unique(files[(splits==s)&(labs==c)])
  pools[s,c]=[[np.flatnonzero(files==i) for i in ids[groups[ids]==g]] for g in np.unique(groups[ids])]
def pick(s,c):
 p=pools[s,c];g=p[rng.integers(len(p))];ids=g[rng.integers(len(g))];return waves[ids[rng.integers(len(ids))]]
def excerpt(x,forced_start=None):
 # Real waveform excerpts: irregular time alignment, pitch, tone and saturation.
 # No additive oscillator or synthetic noise.
 start=int(rng.integers(-3500,10000)) if forced_start is None else forced_start;scale=2**(rng.uniform(-3.2,3.2)/12) if rng.random()<.55 else 1.
 t=start+np.arange(L)*scale
 z=np.interp(t,np.arange(len(x)),x,left=0,right=0).astype(np.float32)
 if rng.random()<.55:
  edge=rng.uniform(200,8500);b,a=signal.butter(1,edge,fs=SR);lo=signal.lfilter(b,a,z).astype(np.float32);g=10**(rng.uniform(-7,7)/20);z=lo+(z-lo)*g
 if rng.random()<.25:
  peak=max(np.max(np.abs(z)),1e-8);gain=rng.uniform(1,2.4);z=np.tanh(z*gain/peak)*peak/gain
 return z*10**rng.uniform(-.75,.15)
def examples(s,num):
 X=np.empty((num,D),np.float32);Y=np.empty((num,B,C),np.float32);weights=np.empty((num,B),np.float32)
 cs=[c for c in range(C) if len(pools[s,c])]
 for start in range(0,num,64):
  n=min(64,num-start);a=np.zeros((n,C,L),np.float32)
  for i in range(n):
   count=min(len(cs),int(rng.choice([1,2,3,4],p=[.30,.42,.23,.05])))
   aligned=rng.random()<.42
   common=int(rng.integers(-3200,1800))
   for c in rng.choice(cs,count,replace=False):
    a[i,c]=excerpt(pick(s,c),common+int(rng.integers(-160,161)) if aligned else None)
  # FFT of each known source only for center target; FFT mix for context.
  mix=a.sum(axis=1)
  frames=np.stack([mix[:,(t+4)*H:(t+4)*H+N]*win for t in CTX],axis=1)
  mixspec=(np.abs(np.fft.rfft(frames,axis=-1))**2).astype(np.float32)@M
  energy=mixspec.sum(-1,keepdims=True)
  feat=np.concatenate([np.log(np.maximum(mixspec/(energy+1e-12),1e-7)),np.log(np.maximum(energy/(energy.max(1,keepdims=True)+1e-12),1e-7))],axis=-1)
  X[start:start+n]=feat.reshape(n,-1)
  F=np.fft.rfft(a[:,:,4*H:4*H+N]*win,axis=-1).astype(np.complex64)
  power=(np.abs(F)**2)@M
  Y[start:start+n]=power.transpose(0,2,1)/(power.sum(axis=1)[:,:,None]+1.e-12)
  w=np.sqrt(power.sum(axis=1));w/=w.sum(axis=1,keepdims=True)+1e-12;weights[start:start+n]=w
 return X,Y,weights
print('Generating train/validation/test 64-band contextual real mixtures',flush=True)
tr=examples(0,47000);va=examples(1,4000);te=examples(2,5000)
mu=tr[0].mean(0);sd=np.maximum(tr[0].std(0),.35)
P=[(rng.standard_normal((D,K))*np.sqrt(2/D)).astype(np.float32),np.zeros(K,np.float32),(rng.standard_normal((K,J))*np.sqrt(2/K)).astype(np.float32),np.zeros(J,np.float32),(rng.standard_normal((J,O))*np.sqrt(1/J)).astype(np.float32),np.zeros(O,np.float32)]
def fwd(x):
 z=(x-mu)/sd;h=np.maximum(z@P[0]+P[1],0);j=np.maximum(h@P[2]+P[3],0);v=(j@P[4]+P[5]).reshape(len(x),B,C);v-=v.max(-1,keepdims=True);p=np.exp(v);p/=p.sum(-1,keepdims=True);return z,h,j,p
def score(d):
 sums=0.
 for start in range(0,len(d[0]),256):
  sl=slice(start,start+256);p=fwd(d[0][sl])[-1];sums+=float(-(d[1][sl]*np.log(p+1e-8)*d[2][sl,:,None]).sum())
 return sums/len(d[0])
mom=[np.zeros_like(p) for p in P];vel=[np.zeros_like(p) for p in P];t=0;best=(1e9,None,0)
for epoch in range(18):
 for ids in np.array_split(rng.permutation(len(tr[0])),int(np.ceil(len(tr[0])/192))):
  x=tr[0][ids];y=tr[1][ids];w=tr[2][ids];z,h,j,p=fwd(x);g=((p-y)*w[:,:,None]/len(x)).reshape(len(x),O)
  grad4=j.T@g;grad5=g.sum(0);gj=(g@P[4].T)*(j>0);grad2=h.T@gj;grad3=gj.sum(0);gh=(gj@P[2].T)*(h>0);grad0=z.T@gh;grad1=gh.sum(0);grads=[grad0,grad1,grad2,grad3,grad4,grad5];t+=1
  for k,gr in enumerate(grads):
   mom[k]=.9*mom[k]+.1*gr;vel[k]=.999*vel[k]+.001*gr*gr
   P[k]-=.0011*(mom[k]/(1-.9**t))/(np.sqrt(vel[k]/(1-.999**t))+1e-8)
 loss=score(va)
 if loss<best[0]:best=(loss,[p.copy() for p in P],epoch+1)
 if epoch%4==0:print('mask',epoch+1,'val',loss,flush=True)
P=best[1]
def arr(name,x):
 f=np.asarray(x).ravel()
 def val(v):
  q=format(float(v),'.8g');return q+('f' if '.' in q or 'e' in q else '.0f')
 return f'inline constexpr float {name}[{len(f)}]={{\n'+',\n'.join(','.join(val(v) for v in f[i:i+12]) for i in range(0,len(f),12))+'\n};\n'
s='// Contextual mask model trained from authorized real audio only.\n#pragma once\nnamespace groove { namespace real_mask08 {\n'
s+=f'inline constexpr int B={B},C={C},D={D},K={K},J={J},O={O};\n'
for name,a in zip(['mean','scale','w1','b1','w2','b2','w3','b3'],[mu,sd]+P):s+=arr(name,a)
(OUT/'mask64.h').write_text(s+'}}\n')
m={'train_windows':47000,'validation_windows':4000,'test_windows':5000,'best_epoch':best[2],'heldout_weighted_cross_entropy':score(te),'uniform_baseline_cross_entropy':float(np.log(C)),'note':'Known mixtures from held-out authorized WAV sources. Cross-entropy does not measure isolated output quality. Rare instruments lack external test recordings.'};(OUT/'mask_metrics.json').write_text(json.dumps(m,indent=2));print(m,flush=True)
