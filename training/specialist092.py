import sys
from pathlib import Path
ROOT=Path(sys.argv[1])
import numpy as np, json,copy
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
f=np.load(ROOT/'features.npz');X,Y,V,VY,T,TY=[f[k] for k in ['X','Y','V','VY','T','TY']]
mean=X.mean(0);sd=np.maximum(X.std(0),.12);X=(X-mean)/sd;V=(V-mean)/sd;T=(T-mean)/sd
# Specialist uses multi-task labels: shared hat family (any subtype), shaker,
# and each explicitly labelled subtype. Generic samples are not used to teach
# that open and closed hats are absent.
Y2=np.concatenate([Y,np.max(Y[:,:3],axis=1,keepdims=True)],1)
V2=np.concatenate([VY,np.max(VY[:,:3],axis=1,keepdims=True)],1)
rng=np.random.default_rng(923)
D=X.shape[1];K=192;J=96;C=16
W=[(rng.standard_normal((D,K))*np.sqrt(2/D)).astype(np.float32), (rng.standard_normal((K,J))*np.sqrt(2/K)).astype(np.float32), (rng.standard_normal((J,C))*np.sqrt(2/J)).astype(np.float32)]
b=[np.zeros(K,np.float32),np.zeros(J,np.float32),np.zeros(C,np.float32)]
p=[*W,*b]; m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p];step=0
# Class balanced loss with top focus, while keeping shared drum evidence.
pos=np.clip((len(Y2)-Y2.sum(0))/np.maximum(Y2.sum(0),1),1,12)**.48;pos[12:15]=0
focus=np.array([2,2,1.3,2,1,1,1,1,1,1,1,1,0,0,0,2],np.float32)
mask=np.ones_like(Y2);mask[:,0]=np.where((Y[:,2]>0)&(Y[:,0]==0),0,1);mask[:,1]=np.where((Y[:,2]>0)&(Y[:,1]==0),0,1)
def sig(z):return 1/(1+np.exp(-np.clip(z,-25,25)))
def predict(A):return sig(np.maximum(0,np.maximum(0,A@W[0]+b[0])@W[1]+b[1])@W[2]+b[2])
def thresh(y,p):
 ts=np.full(y.shape[1],.5);fs=[]
 for k in range(y.shape[1]):
  scores=[]
  for t in np.arange(.10,.91,.025):
   tp=np.sum((p[:,k]>=t)&(y[:,k]>0));fp=np.sum((p[:,k]>=t)&(y[:,k]==0));fn=np.sum((p[:,k]<t)&(y[:,k]>0));scores.append((2*tp/(2*tp+fp+fn+1e-9),t))
  a,t=max(scores);fs.append(a);ts[k]=t
 return np.array(fs),ts
best=None
for ep in range(52):
 for start in range(0,len(X),256):
  if start==0:order=rng.permutation(len(X))
  ids=order[start:start+256]; xx=X[ids];yy=Y2[ids]; ma=mask[ids]
  # Drop spectral features and hidden units lightly to resist source-pack memorization.
  xx=xx*(rng.random(xx.shape)>.035)/.965
  h0=xx@W[0]+b[0];h=np.maximum(0,h0);d1=(rng.random(h.shape)>.12).astype(np.float32)/.88;h*=d1
  z0=h@W[1]+b[1];z=np.maximum(0,z0);d2=(rng.random(z.shape)>.12).astype(np.float32)/.88;z*=d2
  yhat=sig(z@W[2]+b[2]);delta=((yhat-yy)*np.where(yy>0,pos,1)*ma*focus/len(ids)).astype(np.float32)
  dW2=z.T@delta;db2=delta.sum(0);dz=(delta@W[2].T)*(z0>0)*d2;dW1=h.T@dz;db1=dz.sum(0);dh=(dz@W[1].T)*(h0>0)*d1;dW0=xx.T@dh;db0=dh.sum(0)
  gs=[dW0+.00012*W[0],dW1+.00012*W[1],dW2+.00012*W[2],db0,db1,db2]
  step+=1;lr=.0014*(.45+.55*np.cos(np.pi*ep/104))
  for i,(par,g) in enumerate(zip(p,gs)):
   m[i]*=.9;m[i]+=.1*g;v[i]*=.999;v[i]+=.001*g*g;par-=lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1.e-7)
 if ep%2==1:
  pp=predict(V);fs,th=thresh(V2,pp);score=np.mean(fs[[0,1,2,3,15]])*.65+np.mean(fs[:12])*.35
  print('epoch',ep+1,round(score,4),np.round(fs,3),flush=True)
  if best is None or score>best[0]:best=(score,[a.copy() for a in p],th.copy(),ep+1)
  elif ep-best[3]>12:break
_,pp,th,ep=best
for a,x in zip(p,pp):a[:]=x
vp=predict(V);tp=predict(T);np.savez(ROOT/'specialist.npz',mean=mean,scale=sd,w1=W[0],w2=W[1],w3=W[2],b1=b[0],b2=b[1],b3=b[2],threshold=th,val_probs=vp,test_probs=tp)
print('selected',ep,'val',np.round(thresh(V2,vp)[0],3),flush=True)
