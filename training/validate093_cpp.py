"""Verify C++ and Python predictions from identical PCM. Research-only evaluation."""
from pathlib import Path
import numpy as np,sys,json,subprocess,struct
from recognition093 import C,NAMES,PRIOR,metrics
out=Path(sys.argv[1]);exe=out/'groove_cli093'
rawt=np.fromstring(subprocess.check_output([str(exe),'--thresholds']).decode(),sep=' ')
bt=np.r_[rawt,.5,.5]
active=np.load(out/'transfer_model.npz')['active'];pri=[k for k in PRIOR if k in active]
def hierarchy(a):
 p=np.zeros((len(a),C),np.float32);p[:,:15]=a;p[:,2]=np.max(a[:,:3],axis=1);p[:,16]=np.maximum(a[:,6],a[:,7]);return p
d=[np.load(out/f'data{s}.npz') for s in (1,2,3)];b=[hierarchy(np.load(out/f'baseline_probs{s}.npy')) for s in (1,2,3)]
transfer=[np.load(out/f'transfer_probs{s}.npy') for s in (1,2,3)]
t=np.load(out/'transfer_model.npz')['threshold'];nt=np.load(out/'model.npz')['threshold']
def batch(mode):
 W=np.load(out/'waves3.npy',mmap_mode='r')
 p=subprocess.Popen([str(exe),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 z=[]
 for w in W:
  p.stdin.write(struct.pack('<I',w.shape[1]));p.stdin.write(np.ascontiguousarray(w,dtype='<f4').tobytes());p.stdin.flush();r=p.stdout.read(68)
  if len(r)!=68:raise RuntimeError('probe closed')
  z.append(np.frombuffer(r,dtype='<f4').copy())
 p.stdin.close();p.wait();return np.array(z)
def score(i,p,th):return metrics(d[i]['Y'],p,d[i]['M'],th,pri)
# Gate from validation and calibration only, not from already examined test.
bv,bc=score(0,b[0],bt),score(1,b[1],bt)
tv,tc=score(0,transfer[0],t),score(1,transfer[1],t)
chosen=[k for k in pri if all(q['classes'][NAMES[k]]['f1']>=p['classes'][NAMES[k]]['f1']+.02 for q,p in [(tv,bv),(tc,bc)])]
px=batch('--transfer');pn=batch('--candidate');py=np.load(out/'candidate_probs3.npy')
baseline=score(2,b[2],bt);tr=score(2,px,t);nr=score(2,pn,nt)
# Decision-level guarded candidate, not an installed code path: family and
# subtype are scored separately; don't interpret one-hot labels as ground truth.
hybrid=b[2].copy();ht=bt.copy()
for k in chosen:hybrid[:,k]=px[:,k];ht[k]=t[k]
hy=score(2,hybrid,ht)
def parity(a,b):return {'mean_absolute_probability_difference':float(np.mean(abs(a-b))), 'p99_absolute_difference':float(np.quantile(abs(a-b),.99)),'max_absolute_difference':float(np.max(abs(a-b)))}
def ece(y,p,m):
 vals=[]
 for k in pri:
  z=m[:,k]>0;yy=y[z,k];pp=p[z,k];v=0
  for i in range(10):
   ok=(pp>=i/10)&(pp<((i+1)/10 if i<9 else 1.00001))
   if ok.any():v+=float(ok.mean())*abs(float(yy[ok].mean()-pp[ok].mean()))
  vals.append(v)
 return float(np.mean(vals))
r={'baseline_actual_thresholds':rawt.tolist(),'priority_classes':[NAMES[k] for k in pri],'baseline_cpp_test':baseline,'transfer_cpp_test':tr,'new_network_cpp_test':nr,'guarded_hybrid_diagnostic':hy,'guarded_classes_selected_on_val_and_cal':[NAMES[k] for k in chosen],'transfer_parity':parity(px,transfer[2]),'new_network_parity':parity(pn,py),'raw_transfer_ece':ece(d[2]['Y'],px,d[2]['M']),'notes':'Test is previously examined; controlled windows made from real recordings and weak source labels. Not an untouched or natural loop test. Hybrid is research-only score; no change to default plugin.'}
json.dump(r,open(out/'cpp_metrics.json','w'),indent=2);print(json.dumps(r),flush=True)
