"""Targeted top-percussion specialist: fine spectral texture + micro-envelopes.
The common evaluation waveforms remain unchanged; only validation chooses model.
"""
import sys,json,copy
from pathlib import Path
import numpy as np
from scipy import signal,fft
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support
import recognition092 as r
out=Path(sys.argv[2]);rng=np.random.default_rng(9274)
# 3 high-resolution spectral frames, eight high-frequency regions; micro-energy
# envelope after a first differencing highpass. No generated source waveforms.
def extra(w):
 x=w[np.arange(len(w)),np.argmax(np.sum(w*w,axis=2),axis=1)];out=[]
 for st in [0,1536,4608]:
  p=abs(fft.rfft(x[:,st:st+4096]*np.hanning(4096).astype(np.float32),axis=-1))**2
  for lo,hi in zip([1500,2500,3500,5000,7000,9500,12500,16000],[2500,3500,5000,7000,9500,12500,16000,22050]):
   a=p[:,int(np.ceil(lo*4096/r.SR)):int(np.ceil(hi*4096/r.SR))];av=a.mean(1)+1e-12
   out.extend([np.log10(np.maximum(a.max(1)/av,1e-6)),np.log10(np.maximum(np.exp(np.log(a+1e-12).mean(1))/av,1e-6)),np.log10(np.maximum(np.abs(np.diff(a,axis=1)).mean(1)/av,1e-6))])
 # Differenced waveform reveals repeated tiny grains of shakers rather than
 # relying on broad frequency or duration alone.
 d=np.diff(x,axis=1,prepend=0).astype(np.float32);e=(d[:,:5632].reshape(-1,64,88)**2).mean(-1);e/=np.maximum(e.max(1,keepdims=True),1e-12)
 out.extend([np.log10(np.maximum(e[:,i],1e-7)) for i in range(64)])
 return np.concatenate([r.features(w),np.stack(out,axis=1).astype(np.float32)],axis=1)
rows,_=r.catalogue(sys.argv[1]);r.split_rows(rows);pools=r.load_pools(rows);active=[k for k in range(12) if all(len(pools[s][k]) for s in range(3))]
def augment(a):
 a=a.copy();kind=rng.integers(8)
 if kind==1:a=signal.sosfilt(signal.butter(2,float(rng.uniform(1800,15000)),fs=r.SR,output='sos'),a,axis=-1)
 if kind==2:a=signal.sosfilt(signal.butter(2,float(rng.uniform(100,1600)),fs=r.SR,btype='highpass',output='sos'),a,axis=-1)
 if kind==3:a=np.tanh(a*float(rng.uniform(.8,2.8)))
 if kind==4:
  for d in (1134,2560,4800):a[:,d:]+=a[:,:-d]*float(rng.uniform(.07,.18))
 if kind==5:
  d=int(rng.uniform(.04,.12)*r.SR);a[:,d:]+=a[:,:-d]*.23
 if kind==6:
  pos=np.arange(r.L)*rng.uniform(.83,1.20);a=np.stack([np.interp(pos,np.arange(r.L),x,right=0) for x in a])
 if kind==7:a=np.sign(a)*abs(a)**float(rng.uniform(.65,.9))
 return (a/max(np.sqrt(np.mean(a[:,:2205]**2)),.001)).astype(np.float32)
def sample(k):
 p=pools[0][k];a=p[rng.integers(len(p))];return augment(a[rng.integers(len(a))])
XX=[];YY=[]
for st in range(0,32000,128):
 n=min(128,32000-st);X=np.zeros((n,2,r.L),np.float32);Y=np.zeros((n,5),np.float32)
 for i in range(n):
  k=int(rng.choice([0,1,2,3] if rng.random()<.70 else active));X[i]=sample(k)
  if k<4:Y[i,k]=1
  if rng.random()<.62:
   for _ in range(1+int(rng.random()<.15)):
    k2=int(rng.choice([q for q in active if q!=k]));off=int(rng.integers(0,500));X[i,:,off:]+=sample(k2)[:,:r.L-off]*10**(rng.uniform(-13,2)/20)
    if k2<4:Y[i,k2]=1
  if rng.random()<.32:
   end=int(rng.uniform(.065,.30)*r.SR);X[i,:,end:]=0;X[i,:,end-80:end]*=np.linspace(1.,0.,80)
  X[i]/=max(np.sqrt(np.mean(X[i,:,:2205]**2)),1e-5);Y[i,4]=max(Y[i,:3])
 XX.append(extra(X));YY.append(Y)
 if st%4096==0:print('top features',st,flush=True)
X=np.concatenate(XX);Y=np.concatenate(YY)
h=np.load(out/'holdout.npz');V=np.concatenate([extra(x) for x in np.array_split(h['val'],24)]);T=np.concatenate([extra(x) for x in np.array_split(h['test'],30)]);VY=h['val_y'][:,:4];TY=h['test_y'][:,:4];VY=np.c_[VY,VY[:,:3].max(1)];TY=np.c_[TY,TY[:,:3].max(1)]
mean=X.mean(0);sd=np.maximum(X.std(0),.12);X=(X-mean)/sd;V=(V-mean)/sd;T=(T-mean)/sd
m=MLPClassifier(hidden_layer_sizes=(128,64),activation='relu',solver='adam',alpha=.001,batch_size=256,learning_rate_init=.001,random_state=927,max_iter=1,warm_start=True,shuffle=True)
def threshold(y,p):
 a=np.full(5,.5);fs=[]
 for k in range(5):
  rr=[]
  for t in np.arange(.10,.91,.025):
   tp=np.sum((p[:,k]>=t)&(y[:,k]>0));fp=np.sum((p[:,k]>=t)&(y[:,k]==0));fn=np.sum((p[:,k]<t)&(y[:,k]>0));rr.append((2*tp/(2*tp+fp+fn+1e-9),t))
  f,t=max(rr);fs.append(f);a[k]=t
 return np.array(fs),a
best=None
for ep in range(40):
 m.fit(X,Y)
 if ep%2==1:
  pp=m.predict_proba(V);f,t=threshold(VY,pp);score=np.mean(f[:4])*.75+f[4]*.25;print('top epoch',ep+1,round(score,4),np.round(f,3),flush=True)
  if best is None or score>best[0]:best=(score,copy.deepcopy(m),t,ep+1)
  elif ep-best[3]>8:break
_,m,th,ep=best;p=m.predict_proba(T);v=m.predict_proba(V)
def metric(y,p):
 a,b,c,d=precision_recall_fscore_support(y,p>=th,average=None,zero_division=0);return {'f1':c.tolist(),'precision':a.tolist(),'recall':b.tolist(),'support':d.tolist()}
metrics={'validation':metric(VY,v),'test':metric(TY,p),'epoch':ep,'classes':['OpenHat','ClosedHat','HiHat','Shaker','AnyHat']};(out/'top_metrics.json').write_text(json.dumps(metrics,indent=2));np.savez(out/'top_model.npz',mean=mean,scale=sd,w1=m.coefs_[0],w2=m.coefs_[1],w3=m.coefs_[2],b1=m.intercepts_[0],b2=m.intercepts_[1],b3=m.intercepts_[2],threshold=th,val_probs=v,test_probs=p)
print(json.dumps(metrics,indent=2),flush=True)
