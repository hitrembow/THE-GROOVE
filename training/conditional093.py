"""Independent subtype experiment: known open vs closed only. No generic-hat
negatives; no use of held-out test for choosing architecture or threshold."""
from pathlib import Path
import sys,json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,f1_score
from scipy.special import expit
out=Path(sys.argv[1])
d=[np.load(out/f'data{s}.npz') for s in range(4)]
# Candidate subtype features: full multiresolution, and high-band decay/envelope.
def rich(x):
 per=x[:,:420].reshape(-1,12,35)
 # Bands with bin centers around 6-16k; use relative band powers and frame energy.
 hz=44100*np.arange(513)/1024
 from recognition092 import B1
 high=np.unique(B1[(hz>=6000)&(hz<=16000)])
 h=np.log10(np.maximum(np.sum(10**per[:,:,high],axis=2),1e-8))+per[:,:,32]
 return np.concatenate([h,h[:,1:]-h[:,:1],per[:,:,33],per[:,:,34],x[:,549:581]],1)
def mask(a):
 return ((a['Y'][:,0]+a['Y'][:,1])==1)&(a['M'][:,0]>0)&(a['M'][:,1]>0)&(a['mix']!=2)
ok=[mask(a) for a in d];X=[a['X'][o] for a,o in zip(d,ok)];Y=[a['Y'][o,0].astype(int) for a,o in zip(d,ok)]
print('explicit subtype example counts',[len(y) for y in Y],flush=True)
mu=X[0].mean(0);sd=np.maximum(X[0].std(0),.12)
lr=LogisticRegression(C=.035,max_iter=150,random_state=93).fit((X[0]-mu)/sd,Y[0])
p=[lr.predict_proba((x-mu)/sd)[:,1] for x in X[1:]]
hr=[rich(x) for x in X];gb=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.07,l2_regularization=1.5,random_state=93).fit(hr[0],Y[0])
q=[gb.predict_proba(x)[:,1] for x in hr[1:]]
auc={k:float(roc_auc_score(Y[1],v[0])) for k,v in [('logistic',p),('high_band_boost',q)]};selected=max(auc,key=auc.get)
prob=p if selected=='logistic' else q
# Fit a sigmoid calibration on the distinct calibration group only.
def logit(p):return np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
cal=LogisticRegression(C=1).fit(logit(prob[1]).reshape(-1,1),Y[2]);pc=cal.predict_proba(logit(prob[2]).reshape(-1,1))[:,1]
pred=(pc>=.5).astype(int);supported=(pc>=.65)|(pc<=.35)
r={'architecture_selected_by_validation':selected,'validation_auc':auc,'heldout_test_auc':float(roc_auc_score(Y[3],pc)),'heldout_test_balanced_accuracy':float(balanced_accuracy_score(Y[3],pred)),'heldout_test_f1_open':float(f1_score(Y[3],pred)),'heldout_test_f1_closed':float(f1_score(1-Y[3],1-pred)),'test_n':len(pc),'coverage_at_0_65':float(supported.mean()),'accuracy_when_committed':float(np.mean(pred[supported]==Y[3][supported])) if supported.any() else None,'notes':'Explicit subtype labels only. Controlled mixtures from real recordings; not independent annotated natural loops.'}
json.dump(r,open(out/'conditional_metrics.json','w'),indent=2)
np.savez(out/'conditional_logistic.npz',mean=mu,scale=sd,w=lr.coef_[0],b=lr.intercept_,cal_w=cal.coef_ if selected=='logistic' else np.array([]),cal_b=cal.intercept_ if selected=='logistic' else np.array([]))
# Save the alternate classifier parameters only if chosen (numeric trees, no audio).
if selected=='high_band_boost':
 tree=[]
 for predictors in gb._predictors:
  node=predictors[0].nodes;tree.append({name:node[name].tolist() for name in node.dtype.names})
 json.dump({'base':gb._baseline_prediction.tolist(),'trees':tree,'cal_w':cal.coef_.tolist(),'cal_b':cal.intercept_.tolist()},open(out/'conditional_boost.json','w'))
print(json.dumps(r),flush=True)
