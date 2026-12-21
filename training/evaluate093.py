"""Common controlled-event evaluation. Compare exact same real-source examples.
These are not manually annotated original loops. Baseline threshold 0.56 on
0.9.2's 12 trained classes; also report separately recalibrated baseline.
"""
import json,sys,struct,subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from recognition093 import C,NAMES,PRIOR,metrics,threshold
out=Path(sys.argv[1]); cli=out/'groove_cli'
def run_baseline(s):
 dest=out/f'baseline_probs{s}.npy'
 if dest.exists():return np.load(dest)
 W=np.load(out/f'waves{s}.npy',mmap_mode='r')
 p=subprocess.Popen([str(cli),'--presence'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 probs=[]
 for i,w in enumerate(W):
  p.stdin.write(struct.pack('<I',w.shape[1]));p.stdin.write(np.ascontiguousarray(w,dtype='<f4').tobytes());p.stdin.flush()
  buf=p.stdout.read(60)
  if len(buf)!=60:raise RuntimeError('baseline closed unexpectedly')
  probs.append(np.frombuffer(buf,dtype='<f4').copy())
  if i%500==0:print('baseline',s,i,'/',len(W),flush=True)
 p.stdin.close();p.wait();a=np.asarray(probs);np.save(dest,a)
 return a
def as_hierarchy(a):
 p=np.zeros((len(a),C),np.float32);p[:,:15]=a
 p[:,2]=np.max(a[:,:3],axis=1);p[:,16]=np.maximum(a[:,6],a[:,7])
 return p
if __name__=='__main__':
 import time
 # Wait for each split while dataset generation/training runs independently.
 for s in (1,2,3):
  while not (out/f'data{s}.npz').exists():time.sleep(2)
  # np.savez may still be writing when file first appears.
  time.sleep(2)
  run_baseline(s)
 while not (out/'candidate_metrics.json').exists():time.sleep(2)
 model=np.load(out/'model.npz');at=model['active'];pri=[k for k in PRIOR if k in at]
 dt=[np.load(out/f'data{s}.npz') for s in (1,2,3)]
 bb=[as_hierarchy(np.load(out/f'baseline_probs{s}.npy')) for s in (1,2,3)]
 cp=[np.load(out/f'candidate_probs{s}.npy') for s in (1,2,3)]
 bt=np.full(C,.56);bc=threshold(dt[1]['Y'],bb[1],dt[1]['M'],at)
 ct=model['threshold']
 def score(i,p,t,ks=pri,subset=None):
  a=dt[i];z=np.ones(len(p),bool) if subset is None else subset
  return metrics(a['Y'][z],p[z],a['M'][z],t,ks)
 result={'method':'Same controlled event windows derived from source-group-disjoint real recordings. Generic hat labels masked for subtype. Test not used to select epochs/calibration. Entire Tech House pack reserved unscored. Source pack overlap where unavoidable; prior model may have trained on some test source recordings. No claim on natural mixed loops.', 'priority_classes':[NAMES[k] for k in pri], 'test_count':len(dt[2]['Y']),'validation_count':len(dt[0]['Y']),'calibration_count':len(dt[1]['Y']),'baseline_installed_val':score(0,bb[0],bt),'baseline_installed_test':score(2,bb[2],bt),'baseline_recalibrated_val':score(0,bb[0],bc),'baseline_recalibrated_test':score(2,bb[2],bc),'candidate_val':score(0,cp[0],ct),'candidate_calibration':score(1,cp[1],ct),'candidate_test':score(2,cp[2],ct),'conditions':{}}
 for name,subset in [('reverb',dt[2]['A']==4),('overlap',dt[2]['mix']==1),('single',dt[2]['mix']==0),('dry',dt[2]['A']==0)]:
  result['conditions'][name]={'n':int(subset.sum()),'baseline':score(2,bb[2],bt,subset=subset),'candidate':score(2,cp[2],ct,subset=subset)}
 # Conditional subtype accuracy / abstention coverage on explicit single-hat
 # truth, never treat generic hat labels as a third subtype.
 y=dt[2]['Y'];m=dt[2]['M'];ok=(y[:,0]+y[:,1]==1)&(m[:,0]>0)&(m[:,1]>0)&(dt[2]['mix']==0)
 family=cp[2][:,2]>=ct[2];best=np.argmax(cp[2][:,:2],axis=1)
 conf=np.max(cp[2][:,:2],axis=1);commit=family&(conf>=ct[best])&(abs(cp[2][:,0]-cp[2][:,1])>=.10)
 result['hat_subtype']={'explicit_single_n':int(ok.sum()),'committed_n':int((ok&commit).sum()),'coverage':float(np.mean(commit[ok])) if ok.any() else None,'accuracy_on_committed':float(np.mean(best[ok&commit]==np.argmax(y[:,:2],axis=1)[ok&commit])) if (ok&commit).any() else None,'auc_open_vs_closed':float(roc_auc_score(y[ok,0],cp[2][ok,0]-cp[2][ok,1])) if len(set(y[ok,0]))==2 else None}
 # Select candidate per class via validation, not test. Frozen test is an
 # acceptance gate, not a way to tune individual thresholds retrospectively.
 chosen=[]
 for k in pri:
  name=NAMES[k];a=result['candidate_val']['classes'][name]['f1'];base=result['baseline_installed_val']['classes'][name]['f1'];b=result['baseline_recalibrated_val']['classes'][name]['f1']
  if a>=max(base,b)+.02:chosen.append(k)
 result['promote_candidates_from_validation']=[NAMES[k] for k in chosen]
 result['frozen_test_acceptance']={NAMES[k]:bool(result['candidate_test']['classes'][NAMES[k]]['f1']>=result['baseline_installed_test']['classes'][NAMES[k]]['f1']-.02) for k in chosen}
 result['notes']='Onsets not scored here: input windows are already aligned. No evaluation of source separation or real mixed loop labels. No validation for Kick/Tom/Crash and rare instruments if fewer than 4 groups. These stay on prior model.'
 json.dump(result,open(out/'comparison.json','w'),indent=2)
 print(json.dumps({k:result[k] for k in ['baseline_installed_test','baseline_recalibrated_test','candidate_test','hat_subtype','promote_candidates_from_validation','frozen_test_acceptance']},indent=2),flush=True)
