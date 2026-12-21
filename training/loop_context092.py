"""Loop-level presence model; known-source mixtures of real recordings only.
Labels describe presence anywhere in a 1.92 second segment, not event identity.
"""
import sys,json,zipfile,collections
from pathlib import Path
import numpy as np
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
import recognition092 as r
root=Path(sys.argv[2]);rng=np.random.default_rng(9290);rows,_=r.catalogue(sys.argv[1]);r.split_rows(rows);pools=[[[] for _ in range(12)]for _ in range(3)];zs={};LN=r.L*4
for row in rows:
 k=row['cat'];
 if k>=12:continue
 p=row['path'];zs.setdefault(p,zipfile.ZipFile(p)) if p not in zs else None
 sr,a=r.decode(zs[p].read(row['name']));d=np.gcd(sr,r.SR);a=signal.resample_poly(a,r.SR//d,sr//d,axis=0).astype(np.float32).T
 if np.sqrt(np.mean(a*a))>.002:pools[row['split']][k].append(a)
for z in zs.values():z.close()
cm=np.load(root/'context_model.npz');
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-25,25)))
def predict(X):
 X=(X-cm['mean'])/cm['scale'];return sigmoid(np.maximum(0,np.maximum(0,X@cm['w1']+cm['b1'])@cm['w2']+cm['b2'])@cm['w3']+cm['b3'])
def source(s,k):
 arr=pools[s][k];a=arr[rng.integers(len(arr))]
 if a.shape[1]>=LN:
  st=rng.integers(0,max(1,a.shape[1]-LN+1));x=a[:,st:st+LN].copy()
 elif a.shape[1]>=r.SR*.7:
  x=np.tile(a,(1,int(np.ceil(LN/a.shape[1]))))[:,:LN].copy()
 else:
  # Real one-shot replay, not synthesis. Random placement among meter cells.
  x=np.zeros((2,LN),np.float32);cells=[0,1,2,3] if k in [9,4,5] else [0,.5,1.5,2,2.5,3.5]
  for n in rng.choice(cells,size=min(len(cells),rng.integers(2,5)),replace=False):
   j=int(n*LN/4);n=min(a.shape[1],LN-j);x[:,j:j+n]+=a[:,:n]*rng.uniform(.65,1.0)
 if rng.random()<.30:
  hi=float(rng.uniform(2000,11000));x=signal.sosfilt(signal.butter(2,hi,fs=r.SR,output='sos'),x,axis=-1).astype(np.float32)
 return x/max(np.sqrt(np.mean(x*x)),1e-5)
def aggregate(P):
 # Four temporal windows, no memorized drum sequencing. Presence must recur
 # across regions to receive a strong score; max allows sparse drum hits.
 return np.concatenate([P.mean(1),P.max(1),np.median(P,axis=1),P.min(1),P.std(1)],axis=1).astype(np.float32)
def data(s,n):
 ff=[];yy=[]
 for st in range(0,n,48):
  N=min(48,n-st);X=np.zeros((N,2,LN),np.float32);Y=np.zeros((N,12),np.float32)
  for i in range(N):
   k=int(rng.integers(12));X[i]=source(s,k);Y[i,k]=1
   for j in rng.choice([q for q in range(12) if q!=k],size=int(rng.choice([0,1,2,3],p=[.12,.36,.38,.14])),replace=False):X[i]+=source(s,j)*10**(rng.uniform(-12,1)/20);Y[i,j]=1
  W=np.transpose(X.reshape(N,2,4,r.L),(0,2,1,3)).reshape(N*4,2,r.L);W/=np.maximum(np.sqrt(np.mean(W[:,:,:2205]**2,axis=(1,2),keepdims=True)),1e-5)
  pp=predict(r.features(W)).reshape(N,4,16);ff.append(aggregate(pp));yy.append(Y)
  if st%960==0:print('bag',s,st,flush=True)
 return np.concatenate(ff),np.concatenate(yy)
X,Y=data(0,6000);V,VY=data(1,1800);T,TY=data(2,2200)
val=np.zeros_like(VY);test=np.zeros_like(TY);ww=[];bb=[];th=[]
for j in range(12):
 m=LogisticRegression(C=.7,max_iter=400,class_weight='balanced').fit(X,Y[:,j]);v=m.predict_proba(V)[:,1];p=m.predict_proba(T)[:,1];q=[]
 for t in np.arange(.15,.86,.025):
  a=np.sum((v>=t)&(VY[:,j]>0));b=np.sum((v>=t)&(VY[:,j]==0));c=np.sum((v<t)&(VY[:,j]>0));q.append((2*a/(2*a+b+c+1e-9),t))
 f,t=max(q);val[:,j]=v>=t;test[:,j]=p>=t;ww.append(m.coef_[0]);bb.append(m.intercept_[0]);th.append(t)
def met(y,p):
 a,b,c,d=precision_recall_fscore_support(y,p>=.5,average=None,zero_division=0);return {'f1':c.tolist(),'precision':a.tolist(),'recall':b.tolist(),'support':d.tolist(),'macro_f1':float(np.mean(c))}
metrics={'classification_unit':'entire 1.92 s real-source loop mixture, 4 windows; not hit recognition','classes':r.classes[:12],'validation':met(VY,val),'test':met(TY,test),'notes':'Original source recording groups held apart, weak file labels, synthetic mixtures of real audio only; loop presence not per-hit accuracy.'};(root/'loop_context_metrics.json').write_text(json.dumps(metrics,indent=2));np.savez(root/'loop_context_model.npz',w=np.array(ww),b=np.array(bb),threshold=np.array(th));print(json.dumps(metrics,indent=2),flush=True)
