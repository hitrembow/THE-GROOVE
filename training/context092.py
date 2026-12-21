"""Continuous real-loop context classifier. Same file split as event engine.
Do not treat the presence of a class somewhere in a window as a hit label.
"""
import sys,io,zipfile,json,collections
from pathlib import Path
import numpy as np
from scipy import signal
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support
import recognition092 as r
out=Path(sys.argv[2]);rng=np.random.default_rng(9253)
rows,audit=r.catalogue(sys.argv[1]);r.split_rows(rows);pools=[[[] for _ in range(r.C)] for _ in range(3)];zs={}
for i,row in enumerate(rows):
 p=row['path'];zs.setdefault(p,zipfile.ZipFile(p)) if p not in zs else None
 sr,a=r.decode(zs[p].read(row['name']));d=np.gcd(sr,r.SR);a=signal.resample_poly(a,r.SR//d,sr//d,axis=0).astype(np.float32);chunks=[]
 starts=np.linspace(0,max(0,len(a)-r.L),min(8,max(1,int(len(a)/r.L)))).astype(int)
 for st in starts:
  x=np.zeros((2,r.L),np.float32);n=min(r.L,len(a)-st);x[:,:n]=a[st:st+n].T;en=np.sqrt(np.mean(x*x));
  if en<.003:continue
  x/=en;chunks.append(x)
 if chunks:pools[row['split']][row['cat']].append(chunks)
 if i%200==0:print('continuous recordings',i,flush=True)
for z in zs.values():z.close()
active=[k for k in range(12) if all(len(pools[s][k]) for s in range(3))];
def aug(a):
 a=a.copy();kind=rng.integers(8)
 if kind==1:a=signal.sosfilt(signal.butter(2,float(rng.uniform(1200,14000)),fs=r.SR,output='sos'),a,axis=-1)
 if kind==2:a=signal.sosfilt(signal.butter(2,float(rng.uniform(90,1600)),fs=r.SR,btype='highpass',output='sos'),a,axis=-1)
 if kind==3:a=np.tanh(a*float(rng.uniform(.8,2.5)))
 if kind==4:
  for d in (1134,2560,4800):a[:,d:]+=a[:,:-d]*float(rng.uniform(.08,.18))
 if kind==5:
  d=int(rng.uniform(.04,.12)*r.SR);a[:,d:]+=a[:,:-d]*.23
 if kind==6:
  pos=np.arange(r.L)*rng.uniform(.83,1.20);a=np.stack([np.interp(pos,np.arange(r.L),x,right=0) for x in a])
 return (a/max(np.sqrt(np.mean(a*a)),.001)).astype(np.float32)
def sample(s,k):
 p=pools[s][k];a=p[rng.integers(len(p))];return aug(a[rng.integers(len(a))])
def setdata(s,n,mix=.65):
 xx=[];yy=[];ww=[];md=[]
 for st in range(0,n,128):
  nn=min(128,n-st);X=np.zeros((nn,2,r.L),np.float32);Y=np.zeros((nn,16),np.float32);M=np.zeros(nn,np.int8)
  for i in range(nn):
   k=int(rng.choice(active));X[i]=sample(s,k);Y[i,k]=1
   if rng.random()<mix:
    for _ in range(1+int(rng.random()<.2)):
     k2=int(rng.choice([m for m in active if m!=k and not Y[i,m]]));off=int(rng.integers(0,2000));X[i,:,off:]+=sample(s,k2)[:,:r.L-off]*(10**(rng.uniform(-12,1)/20));Y[i,k2]=1;M[i]=1
   Y[i,15]=max(Y[i,:3]);X[i]/=max(np.sqrt(np.mean(X[i,:,:2205]**2)),.001)
  xx.append(r.features(X));yy.append(Y);md.append(M)
  if s>0:ww.append(X)
  if st%4096==0:print('context features',s,st,flush=True)
 return np.concatenate(xx),np.concatenate(yy),np.concatenate(md),np.concatenate(ww) if ww else None
X,Y,_,_=setdata(0,30000);V,VY,VM,VW=setdata(1,1800);T,TY,TM,TW=setdata(2,2400)
# Retain only event-label metrics plus a separate context family metric. The
# generic hat category remains distinct for legacy comparisons.
mu=X.mean(0);sd=np.maximum(X.std(0),.12);X=(X-mu)/sd;V=(V-mu)/sd;T=(T-mu)/sd
m=MLPClassifier(hidden_layer_sizes=(160,80),activation='relu',solver='adam',alpha=.001,batch_size=256,learning_rate_init=.001,random_state=925,max_iter=1,warm_start=True,shuffle=True)
import copy
best=None
active2=active+[15]
def threshold(y,p):
 a=np.full(16,.5);fs=[]
 for k in range(16):
  rr=[]
  for t in np.arange(.15,.86,.025):
   tp=np.sum((p[:,k]>=t)&(y[:,k]>0));fp=np.sum((p[:,k]>=t)&(y[:,k]==0));fn=np.sum((p[:,k]<t)&(y[:,k]>0));rr.append((2*tp/(2*tp+fp+fn+1e-9),t))
  f,t=max(rr);fs.append(f);a[k]=t
 return np.array(fs),a
for ep in range(35):
 m.fit(X,Y)
 if ep%2==1:
  v=m.predict_proba(V);f,t=threshold(VY,v);score=(np.mean(f[active2])+f[3]+f[15])/3;print('context epoch',ep+1,round(score,4),np.round(f,3),flush=True)
  if best is None or score>best[0]:best=(score,copy.deepcopy(m),t,ep+1)
  elif ep-best[3]>8:break
_,m,th,ep=best;p=m.predict_proba(T);v=m.predict_proba(V)
def metric(y,p):
 a,b,c,d=precision_recall_fscore_support(y,p>=th,average=None,zero_division=0);return {'f1':c.tolist(),'precision':a.tolist(),'recall':b.tolist(),'support':d.tolist(),'macro_f1':float(np.mean(c[active2]))}
metrics={'classification_unit':'480 ms uninterrupted real-source context, not individual hits','classes':r.classes+['AnyHat'],'validation':metric(VY,v),'test':metric(TY,p),'test_single':metric(TY[TM==0],p[TM==0]),'test_mixed':metric(TY[TM==1],p[TM==1]),'notes':'Same source group split, different continuous audio excerpts. Scores cannot be substituted for event F1.'}
(out/'context_metrics.json').write_text(json.dumps(metrics,indent=2));np.savez(out/'context_model.npz',mean=mu,scale=sd,w1=m.coefs_[0],w2=m.coefs_[1],w3=m.coefs_[2],b1=m.intercepts_[0],b2=m.intercepts_[1],b3=m.intercepts_[2],threshold=th,val_probs=v,test_probs=p)
np.savez(out/'context_holdout.npz',val=VW,val_y=VY,test=TW,test_y=TY,VM=VM,TM=TM)
print(json.dumps(metrics,indent=2),flush=True)
