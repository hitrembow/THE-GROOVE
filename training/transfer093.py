"""Research alternative: freeze 0.9.2 trained audio encoders and learn masked
heads from expanded authentic corpus. Diagnostic reuse of controlled holdout:
not a new independent test, no release without annotated original loops."""
import sys,re,base64,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from recognition093 import C,NAMES,PRIOR,metrics,threshold
out=Path(sys.argv[1]);src=Path(sys.argv[2])
def get_encoder(name):
 t=''.join(p.read_text() for p in sorted(src.glob('Recognition092_*.inc')))
 start=t.index('namespace '+name+' {');end=t.index('\n}',start);q=t[start:end]
 D,K,J,O=map(int,re.search(r'D=(\d+),K=(\d+),J=(\d+),O=(\d+)',q).groups())
 def arr(k):return np.array([float(v.rstrip('f')) for v in re.search(r'float '+k+r'\[\]=\{(.*?)\};',q,re.S).group(1).split(',')],np.float32)
 def wt(i,shape):
  s=float(re.search(r'float s'+str(i)+r'=(.*?);',q).group(1).rstrip('f'))
  raw=re.search(r'auto w'+str(i)+r'=decode\((.*?),\s*\d+\);',q,re.S).group(1)
  b=''.join(re.findall(r'"([^"]+)"',raw))
  return np.frombuffer(base64.b64decode(b),np.int8).astype(np.float32).reshape(shape)*s
 return [arr('mean'),arr('scale'),wt(1,(D,K)),arr('b1'),wt(2,(K,J)),arr('b2'),wt(3,(J,O)),arr('b3')]
enc=[get_encoder(k) for k in ('general','specialist')]
def emb(x):
 r=[]
 for m,s,w1,b1,w2,b2,w3,b3 in enc:
  z=np.clip((x[:,:617]-m)/s,-30,30)
  h=np.maximum(0,z@w1+b1);a=np.maximum(0,h@w2+b2);lg=a@w3+b3
  r.extend([a,lg])
 return np.concatenate([*r,x[:,617:]],1).astype(np.float32)
d=[np.load(out/f'data{s}.npz') for s in range(4)]
E=[emb(np.asarray(a['X'])) for a in d];mu=E[0].mean(0);sd=np.maximum(E[0].std(0),.12)
X=[np.clip((a-mu)/sd,-20,20) for a in E];Y=[a['Y'] for a in d];M=[a['M'] for a in d]
pri=[k for k in PRIOR if all(np.sum(y[:,k]*m[:,k])>=10 for y,m in zip(Y,M))]
active=[k for k in range(C) if all(np.sum(y[:,k]*m[:,k])>=10 for y,m in zip(Y,M))]
print('transfer D',X[0].shape[1], 'pri',pri,flush=True)
# Train classwise linear adapters with moderate regularization. Select
# regularization on epoch-validation only; no test score used.
models=[];scores=[]
for c in (.005,.025,.10):
 W=np.zeros((X[0].shape[1],C),np.float32);b=np.zeros(C,np.float32)
 for k in range(C):
  ok=M[0][:,k]>0;yt=Y[0][ok,k]
  if len(set(yt))<2:continue
  weight=np.where(yt>0,np.sqrt(np.clip((len(yt)-yt.sum())/max(yt.sum(),1),1,12)),1)
  lr=LogisticRegression(C=c,max_iter=130,random_state=93).fit(X[0][ok],yt,sample_weight=weight)
  W[:,k]=lr.coef_[0];b[k]=lr.intercept_[0]
 p=expit(X[1]@W+b);th=threshold(Y[1],p,M[1],pri)
 val=metrics(Y[1],p,M[1],th,pri)
 print('linear',c,val['macro_f1'],{k:round(v['f1'],3) for k,v in val['classes'].items()},flush=True)
 models.append((W,b));scores.append(val['macro_f1'])
W,b=models[int(np.argmax(scores))]
P=[expit(x@W+b) for x in X[1:]]
# Robust threshold: two independent source-group splits. Choose maximizer of
# the *minimum* F1 across validation and calibration rather than allowing a
# tiny calibration source group to drive thresholds to extremes.
th=np.full(C,.5,np.float32)
for k in active:
 opts=[]
 for t in np.arange(.15,.86,.025):
  fs=[]
  for j in (0,1):
   yy=Y[j+1][:,k];ok=M[j+1][:,k]>0;pp=P[j][:,k]>=t;fs.append(2*np.sum(yy[ok]*pp[ok])/max(1,yy[ok].sum()+pp[ok].sum()))
  opts.append((min(fs)+.2*np.mean(fs),-abs(t-.5),t))
 th[k]=max(opts)[2]
np.savez(out/'transfer_model.npz',mean=mu,scale=sd,w=W,b=b,threshold=th,active=active)
for j,p in enumerate(P,1):np.save(out/f'transfer_probs{j}.npy',p)
# Diagnostic comparison uses previously examined test; no fresh generalization claim.
r={name:metrics(Y[j],P[j-1],M[j],th,pri) for j,name in [(1,'val'),(2,'cal'),(3,'test')]};r.update({'chosen_C':[.005,.025,.1][int(np.argmax(scores))],'validation_scores':scores,'notes':'Frozen encoders from 0.9.2; older training may overlap with these source recordings. Re-used the diagnostic test from the first experiment, not a new independent test.'})
json.dump(r,open(out/'transfer_metrics.json','w'),indent=2);print(json.dumps(r),flush=True)
