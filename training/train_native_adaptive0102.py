"""Third training phase on intact isolated loop mixtures, with replay."""
import sys,json
import numpy as np
from train_adaptive0102 import Model,save,OUT
from family099 import NAMES
rng=np.random.default_rng(102221)
m=np.load(OUT/'masks_final.npz');model=Model(325,112,80,448,m)
a=np.load(OUT/'train_masks.npz');b=np.load(OUT/'hard_masks.npz');c=np.load(OUT/'native_train_masks.npz');v=[np.load(OUT/f'{tag}_masks.npz') for tag in ('cal','native_cal')]
ix=rng.choice(len(a['X']),20000,replace=False)
X=model.norm(np.concatenate([a['X'][ix],b['X'],c['X']]))
Y=np.concatenate([a['Y'][ix],b['Y'],c['Y']]);W=np.concatenate([a['W'][ix],b['W'],c['W']]);V=[model.norm(j['X']) for j in v]
def evaluate():
 z=[]
 for x,y in zip(V,v):
  p=model.probs(x,True);a=y['Y'];w=y['W'];den=(a*w[:,:,None]).sum((0,1));num=(np.abs(p-a)*w[:,:,None]).sum((0,1));err=num/np.maximum(den,1e-6)
  z.append({'macro':float(err[:6].mean()),'class':{k:float(q) if d>1e-5 else None for k,q,d in zip(NAMES,err,den)}})
 return {'combined_macro':float(np.mean([x['macro'] for x in z])),'arranged_shots':z[0],'native_loops':z[1]}
init=evaluate();best=(init['combined_macro'],0,model.state(),init);reports=[]
for ep in range(10):
 order=rng.permutation(len(X))
 for i in range(0,len(order),256):
  ids=order[i:i+256];x=X[ids];a=Y[ids];f=W[ids];h,z,l=model.forward(x);l=l.reshape(-1,64,7);l-=l.max(-1,keepdims=True);q=np.exp(l);q/=q.sum(-1,keepdims=True)
  aw=a*np.array([1.,1.4,1.5,1.15,1.1,.9,.9],'f4');g=q*aw.sum(-1,keepdims=True)-aw
  cost=(a<.005).astype('f4')*np.array([1,1.3,1.4,1.2,1.2,1.,.5],'f4');g+=.18*q*(cost-(q*cost).sum(-1,keepdims=True))
  g=(g*f[:,:,None]/len(ids)).reshape(-1,448);model.update(x,h,z,g,.00035 if ep<6 else .00018)
 z=evaluate();reports.append(z);print('native mask epoch',ep+1,z,flush=True)
 if z['combined_macro']<best[0]:best=(z['combined_macro'],ep+1,model.state(),z)
save(best[2],'masks_native.npz');json.dump({'base':init,'selected':best[1],'best':best[3],'epochs':reports},open(OUT/'native_mask_metrics.json','w'),indent=2)
