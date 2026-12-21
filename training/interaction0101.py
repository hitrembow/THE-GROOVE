"""Research only: fine tune 099 on supervised real-recording mixtures, with
family-balanced positive terms and a leakage penalty. Existing source-group
splits preserved. Selection on calibration, evaluation on legacy holdout.
No audio is written in this script. Does not overwrite shipping weights."""
import numpy as np, json, sys
from pathlib import Path
base=Path(sys.argv[1]);out=base/'research0101';old=base/'research099'
train=np.load(old/'data0.npz');val=np.load(old/'data1.npz');test=np.load(old/'data3.npz')
m={k:v.copy() for k,v in np.load(old/'model.npz').items()}
names=['Kick','Hats','Shaker/Tambourine','Clap/Snare','Conga/Bongo','Toms','Other']
def load(d):
 return ((d['X']-m['mean'])/m['scale'],d['Y'],d['W'],d['partial'])
X,Y,F,P=load(train);V=load(val);T=load(test)
pars=[m[k] for k in ('w1','w2','w3','b1','b2','b3')]
def forward(x):
 w1,w2,w3,b1,b2,b3=pars
 h=np.maximum(x@w1+b1,0);z=np.maximum(h@w2+b2,0)
 l=(z@w3+b3).reshape(-1,64,7);l-=l.max(-1,keepdims=True);q=np.exp(l);q/=q.sum(-1,keepdims=True)
 return h,z,q
def evaluate(d):
 x,y,w,p=d;er=np.zeros(7);den=np.zeros(7);ce=0.;mass=[]
 for s in range(0,len(x),256):
  sl=slice(s,s+256);q=forward(x[sl])[-1];a=y[sl];f=w[sl];pt=p[sl];g=~pt
  err=np.abs(q[g]-a[g])*f[g,:,None];er+=err.sum((0,1));den+=(a[g]*f[g,:,None]).sum((0,1))
  losses=-(a*np.log(q+1e-8)).sum(-1);losses[pt]=-(a[pt,:,0]*np.log(q[pt,:,0]+1e-8)+(1-a[pt,:,0])*np.log(1-q[pt,:,0]+1e-8));ce+=(losses*f).sum()
  k=(a[:,:,0]*f).sum(-1);mass.extend((q[:,:,0]*f).sum(-1)[pt&(k<1e-7)])
 errors=[float(er[i]/den[i]) if den[i]>1e-6 else None for i in range(7)]
 return {'loss':float(ce/len(x)),'macro_priority_error':float(np.mean([errors[i] for i in (1,2,3,4)])),'family_error':dict(zip(names,errors)),'kick_negative_mass':float(np.mean(mass))}
initial=evaluate(V);initial_test=evaluate(T);print('baseline',initial,flush=True)
rng=np.random.default_rng(20261221);mm=[np.zeros_like(p) for p in pars];vv=[np.zeros_like(p) for p in pars];step=0
best=(initial['macro_priority_error'],0,[p.copy() for p in pars],initial)
# More cost for missing shaker/clap/hand-drum spectral mass; no fake labels
weights=np.array([1.,1.15,1.35,1.25,1.25,.85,.85],'f4')
for ep in range(6):
 order=rng.permutation(len(X))
 for i in range(0,len(X),256):
  ids=order[i:i+256];xx=X[ids];a=Y[ids];f=F[ids];p=P[ids];h,z,q=forward(xx)
  aw=a*weights;g=q*aw.sum(-1,keepdims=True)-aw
  # Penalise mass put into absent groups when the true stems do not contain them.
  absent=(a<.005).astype('f4');cost=absent*np.array([1.,1.2,1.4,1.2,1.2,.9,.5],'f4')
  g+=.18*q*(cost-(q*cost).sum(-1,keepdims=True))
  if p.any():
   d=q[p,:,0]-a[p,:,0];g[p]=-d[:,:,None]*q[p]/np.maximum(1-q[p,:,0,None],1e-6);g[p,:,0]=d
  g=(g*f[:,:,None]/len(ids)).reshape(-1,448)
  dz=(g@pars[2].T)*(z>0);dh=(dz@pars[1].T)*(h>0);gs=[xx.T@dh,h.T@dz,z.T@g,dh.sum(0),dz.sum(0),g.sum(0)]
  step+=1
  for k,(v,d) in enumerate(zip(pars,gs)):
   mm[k]=.9*mm[k]+.1*d;vv[k]=.999*vv[k]+.001*d*d;v-=.00025*(mm[k]/(1-.9**step))/(np.sqrt(vv[k]/(1-.999**step))+1e-7)
 e=evaluate(V);print('epoch',ep+1,e,flush=True)
 if e['macro_priority_error']<best[0] and e['loss']<=initial['loss']*1.04 and e['kick_negative_mass']<=initial['kick_negative_mass']*1.15:best=(e['macro_priority_error'],ep+1,[p.copy() for p in pars],e)
for v,q in zip(pars,best[2]):v[:]=q
check=evaluate(T);print('selected',best[1],check,flush=True)
np.savez(out/'candidate.npz',**m)
json.dump({'calibration_baseline':initial,'calibration_candidate':best[3],'selected_epoch':best[1],'reserved_baseline':initial_test,'reserved_candidate':check,'note':'Historical data and source-group diagnostic previously used; masked spectral mass not per-event F1. Candidate not active without native mixed event evaluation.'},open(out/'interaction_training.json','w'),indent=2)
