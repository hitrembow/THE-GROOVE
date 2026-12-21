"""Pretest validation/calibration of a conservative 096/097 score fusion.
No reserved test data or labels are opened here. If no combination preserves
the old validation performance sufficiently, the blend falls back to 096.
"""
from pathlib import Path
import numpy as np,json,sys
from scipy.special import expit
from handdrum096 import eval_scores
base=Path(sys.argv[1]).resolve();out=base/'research097';old=base/'research096'
models=[np.load(old/'model_final.npz'),np.load(out/'model_final.npz')]
def predict(x,m):
 x=np.clip((x-m['mean'])/m['scale'],-20,20)
 return expit((np.maximum(0,np.maximum(0,x@m['w1']+m['b1'])@m['w2']+m['b2'])@m['w3']+m['b3']).ravel())
items=[]
for path,prefix,s in [(old,'',1),(old,'native_',1),(old,'',2),(old,'native_',2),(out,'',1)]:
 d=np.load(path/f'{prefix}data{s}.npz');g=json.load(open(path/f'{prefix}truth{s}.json'));x=d['X']
 items.append((predict(x,models[0]),predict(x,models[1]),d['group'],g));del x,d
def metrics(alpha,t,gap):
 return [eval_scores((1-alpha)*a+alpha*b,groups,g['truth'],g['meta'],t,gap) for a,b,groups,g in items]
fixed=metrics(0,float(models[0]['threshold']),int(models[0]['gap']))
def relevant(r):return [r[i]['controlled' if i in (0,2) else 'native_proxy']['f1'] for i in range(4)]
baseline=relevant(fixed);best=None
for alpha in [0,.25,.5,.75,1]:
 for t in [.5,.55,.6,.65,.7,.75,.8,.85]:
  for gap in [3,4]:
   r=metrics(alpha,t,gap);q=relevant(r)
   # Maintain old controlled recognition within 1.5 pp on validation and
   # calibration, native within 2.5 pp. Use no test to choose parameters.
   feasible=all(q[i]>=baseline[i]-(.015 if i in (0,2) else .025) for i in range(4))
   if not feasible:continue
   score=.31*np.mean([q[0],q[2]])+.21*np.mean([q[1],q[3]])+.30*r[4]['native_proxy']['f1']+.18*r[4]['controlled']['f1']
   if best is None or score>best[0]:best=(score,alpha,t,gap,r)
assert best
json.dump({'alpha_new':best[1],'threshold':best[2],'gap':best[3],'selection_score':best[0],'baseline':fixed,'metrics':best[4],'gates':'old exact <=1.5pp drop, old native proxy <=2.5pp drop on val and calibration','test_used_for_selection':False},open(out/'fusion_selection.json','w'),indent=2)
print('frozen fusion',best[:4], 'old',relevant(best[4]), 'new',best[4][4],flush=True)
