"""Independent new source-family holdout plus repeated historical diagnostic.
All predictions from actual portable C++ inference on the same PCM.
"""
import json,subprocess,struct,sys,time
from pathlib import Path
import numpy as np
from recognition093 import C,NAMES,metrics
base=Path(sys.argv[1]);out=base/'research094';prev=base/'research093';oldexe=prev/'groove_cli093';newexe=out/'groove_cli094'
P=[0,1,2,3,4,5,6,7]
def waitfile(p):
 while not p.exists():time.sleep(2)
 time.sleep(.5)
def run(exe,mode,wavepath,cache):
 if cache.exists():return np.load(cache)
 W=np.load(wavepath,mmap_mode='r')
 p=subprocess.Popen([str(exe),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 z=[];n=15 if mode=='--presence' else 17
 for i,w in enumerate(W):
  p.stdin.write(struct.pack('<I',w.shape[1]));p.stdin.write(np.ascontiguousarray(w,dtype='<f4').tobytes());p.stdin.flush();r=p.stdout.read(n*4)
  if len(r)!=n*4:raise RuntimeError('probe closed')
  z.append(np.frombuffer(r,dtype='<f4').copy())
  if i%1000==0:print(mode,wavepath.name,i,flush=True)
 p.stdin.close();p.wait();a=np.stack(z)
 if n==15:
  b=np.zeros((len(a),C),np.float32);b[:,:15]=a;b[:,2]=np.max(a[:,:3],axis=1);b[:,16]=np.maximum(a[:,6],a[:,7]);a=b
 np.save(cache,a);return a
keys=[('newval',out/'waves1.npy',out/'data1.npz'),('newcal',out/'waves2.npy',out/'data2.npz'),('newtest',out/'waves3.npy',out/'data3.npz'),('original',out/'original_waves.npy',out/'original_test.npz'),('loop',out/'loop_waves.npy',out/'loop_test.npz'),('oldtest',prev/'waves3.npy',prev/'data3.npz')]
allp={}
for key,w,d in keys:
 waitfile(d);waitfile(w)
 allp[key]=[run(oldexe,'--presence',w,out/f'{key}_092.npy'),run(oldexe,'--transfer',w,out/f'{key}_093.npy')]
waitfile(newexe);waitfile(out/'transfer_model.npz')
for key,w,d in keys:allp[key].append(run(newexe,'--094',w,out/f'{key}_094.npy'))
raw=np.fromstring(subprocess.check_output([str(oldexe),'--thresholds']).decode(),sep=' ')
bt=np.r_[raw,.5,.5];t3=np.load(prev/'transfer_model.npz')['threshold'];t4=np.load(out/'transfer_model.npz')['threshold'];ths=[bt,t3,t4];names=['0.9.2','0.9.3 transfer','0.9.4 transfer']
res={}
def score(ds,p,th,classes):return metrics(ds['Y'],p,ds['M'],th,classes)
for key,w,d in keys:
 if key=='loop':continue
 ds=np.load(d);active=[k for k in P if (ds['Y'][:,k]*ds['M'][:,k]).sum()>=3]
 res[key]={name:score(ds,p,th,active) for name,p,th in zip(names,allp[key],ths)}
# Layered actual one-shots: simultaneous presence of clap and snare, not one-hot.
ds=np.load(out/'original_test.npz');ok=ds['kind']=='layer'
res['layer_joint']={name:{'n':int(ok.sum()),'both':int(np.sum((p[ok,4]>=th[4])&(p[ok,5]>=th[5]))),'at_least_one':int(np.sum((p[ok,4]>=th[4])|(p[ok,5]>=th[5]))),'clap':int(np.sum(p[ok,4]>=th[4])),'snare':int(np.sum(p[ok,5]>=th[5]))} for name,p,th in zip(names,allp['original'],ths)}
# File-level weak loop category coverage: at least 25% of candidate windows
# exhibit the expected family, no ground-truth onset precision claim.
ld=np.load(out/'loop_test.npz');kinds=ld['kind'];ids=ld['loop_id']
res['loop_coverage']={}
for name,p,th in zip(names,allp['loop'],ths):
 z={}
 for k,kidx in [('hat',2),('shaker',3),('ride',None)]:
  scores=[]
  for i,t in enumerate(kinds):
   if t!=k:continue
   v=p[ids==i]
   if kidx is None:scores.append(float(np.mean((v[:,2]>=th[2])|(v[:,3]>=th[3]))))
   else:scores.append(float(np.mean(v[:,kidx]>=th[kidx])))
  z[k]={'n':len(scores),'mean_candidate_window_fraction':float(np.mean(scores)) if scores else None,'loops_at_least_25_percent':int(np.sum(np.array(scores)>=.25))}
 res['loop_coverage'][name]=z
# Guard candidate classes based on old val/cal and new val/cal (never test).
# Preserve existing 0.9.3 diagnostic guard as comparator; no installed routing.
old_guard=[1,2,4,6]
od=[np.load(prev/f'data{s}.npz') for s in (1,2)]
oldbase=[]
for s,d in enumerate(od,1):
 b0=np.load(prev/f'baseline_probs{s}.npy');b=np.zeros((len(b0),C),np.float32);b[:,:15]=b0;b[:,2]=np.max(b0[:,:3],axis=1);b[:,16]=np.maximum(b0[:,6],b0[:,7]);p3=np.load(prev/f'transfer_probs{s}.npy')
 oldbase.append((d,b,p3,np.load(out/f'old_probs{s}.npy')))
selected=[]
for k in P:
 j=1 if k in old_guard else 0
 # Candidate has to be no worse than -2 pp historical val/cal, plus average
 # >=2 pp gain in new validation/calibration. No selecting against test.
 old_deltas=[]
 for d,b,p3,p4 in oldbase:
  old_deltas.append(score(d,p4,t4,[k])['macro_f1']-score(d,p3 if j==1 else b,ths[j],[k])['macro_f1'])
 new_deltas=[]
 for key,_,df in keys[:2]:
  d=np.load(df);a=allp[key]
  new_deltas.append(score(d,a[2],t4,[k])['macro_f1']-score(d,a[j],ths[j],[k])['macro_f1'])
 if min(old_deltas)>=-.02 and np.mean(new_deltas)>=.02:selected.append(k)
res['guard_selected_on_val_cal_only']=[NAMES[k] for k in selected]
for key in ('newtest','original','oldtest'):
 ds=np.load(next(d for k,w,d in keys if k==key));active=[k for k in P if np.sum(ds['Y'][:,k]*ds['M'][:,k])>=3]
 h=allp[key][0].copy();t=bt.copy()
 for k in old_guard:h[:,k]=allp[key][1][:,k];t[k]=t3[k]
 res[key]['0.9.3 guarded']=score(ds,h,t,active)
 for k in selected:h[:,k]=allp[key][2][:,k];t[k]=t4[k]
 res[key]['0.9.4 guarded']=score(ds,h,t,active)
res['parity']={'new_controlled_mean_abs_probability_error':float(np.mean(abs(allp['newtest'][2]-np.load(out/'new_probs3.npy')))),'old_diagnostic_mean_abs_probability_error':float(np.mean(abs(allp['oldtest'][2]-np.load(out/'old_probs3.npy'))))}
res['notes']='Original one-shots are never augmented in the test. Label truth from filename/folder is weak, not professionally annotated. Vol.1 and specified EDM folder families reserved; additional layering/shaker source-group holdout shares bank. Mixed controlled examples are generated from held-out recordings; generic loop negatives are masked. Historical diagnostic reused; previous models may have seen historical recordings. Prior/new comparison at identical PCM. No blind original mixed-loop F1, no separation or installation validation.'
json.dump(res,open(out/'compiled_metrics.json','w'),indent=2);print('DONE',json.dumps({k:{n:round(v['macro_f1'],4) for n,v in res[k].items()} for k in ('newtest','original','oldtest')}),flush=True)
