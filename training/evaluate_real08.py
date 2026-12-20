"""Private real WAV-derived supervised mixture tests, no synthetic drum sounds."""
import numpy as np,subprocess,struct,json
from scipy import signal
from pathlib import Path
from prepare_real08 import OUT,NAMES,SR
b=np.load(OUT/'index.npz');w=np.load(OUT/'waves.npy',mmap_mode='r')
r=np.random.default_rng(1284);lab=b['labels'];files=b['files'];spl=b['splits']
pools={k:np.flatnonzero((lab==k)&(spl==2)) for k in range(len(NAMES))}
# Actual audio stems from heldout recordings, no generated tones or percussion.
# Both isolated and overlapping onset conditions, different real classes.
cases=[(9,[9,4,7]),(9,[9,5,0]),(4,[4,9,1]),(5,[5,9,3]),(6,[6,9,3]),(7,[7,9,4]),(0,[0,9,7]),(1,[1,9,4]),(3,[3,9,6]),(8,[8,9,4]),(10,[10,9,0]),(11,[11,9,4]),(9,[9,6,0]),(6,[6,7,9]),(7,[7,6,4])]
n=int(SR*60/128*4);beat=n/4
m=[]
for i,(t,cs) in enumerate(cases):
 stems={};ids={}
 for j,k in enumerate(cs):
  src=int(r.choice(pools[k]));v=np.array(w[src]);v/=max(np.max(np.abs(v)),1e-8)
  # Same real waveform, optionally apply a real-world filter/saturation.
  if k==9 and i==1:
   q=signal.butter(2,120,fs=SR,btype='high',output='sos');v=signal.sosfilt(q,v).astype(np.float32)
  if k==9 and i==12:v=np.tanh(v*2.7).astype(np.float32)
  v/=max(np.max(np.abs(v)),1e-7)
  a=np.zeros(n,np.float32)
  gain=1. if k==t else .65
  for beatidx in range(4):
   off=int(beat*beatidx+(0 if j%2==0 else .13*beat))
   if j==2:off=int(beat*beatidx) # coincident transients
   end=min(n,off+len(v));v2=v[:end-off]*gain
   a[off:end]+=v2
  stems[k]=a;ids[k]=int(files[src])
 mix=sum(stems.values()).astype(np.float32);scale=max(1.,np.max(np.abs(mix))/.85)
 mix/=scale;target=stems[t]/scale
 # Use true stereo-linked channels via real audio with panning (no synthetic sources).
 ch=2 if i%2 else 1
 if ch==2:
  mix=np.stack([mix,np.array(sum(stems[k]*(.8 if k==t else 1.05) for k in cs)/scale,np.float32)])
  target=np.stack([target,target*.8]).astype(np.float32)
 else:mix=mix[None,:];target=target[None,:]
 m.append((t,cs,mix.astype(np.float32),target.astype(np.float32),ch,ids))
raw=b''.join(struct.pack('<IIII',n,SR,ch,t)+mix.tobytes()+target.tobytes() for t,cs,mix,target,ch,ids in m)
import sys
exe=sys.argv[1]
out=subprocess.check_output([exe],input=raw);pos=0;rows=[]
def db(v):return 10*np.log10(max(v,1e-14))
for i,(t,cs,mix,target,ch,ids) in enumerate(m):
 valid,support,null,num=struct.unpack_from('<IIII',out,pos);pos+=16
 a=np.frombuffer(out,dtype='<f4',offset=pos,count=4*n*ch).reshape(4,ch,n);pos+=4*n*ch*4
 est,removed,moved,true_move=a;other=mix-target
 assert valid and null and np.isfinite(a).all()
 base=float(np.sum(target**2));e=float(np.sum((removed-other)**2))
 oracle=other+true_move;before=float(np.sum((mix-oracle)**2));after=float(np.sum((moved-oracle)**2))
 # Removal residual error compared with untouched mix (10 dB means 90%
 # reduction of squared target+collateral error). This is not a percent of isolation.
 row={'case':i+1,'target':NAMES[t],'mixture':[NAMES[k] for k in cs],'support':bool(support),'raw_estimation_db':round(db(base/max(float(np.sum((target-est)**2)),1e-20)),2),'markers':int(num),'exact_null':bool(null),'remove_improvement_db':round(db(base/max(e,1e-20)),2),'move_error_improvement_db':round(db(before/max(after,1e-20)),2) if before>1e-12 else None,'non_target_error_db_relative_to_other':round(db(e/max(float(np.sum(other**2)),1e-20)),2),'difference_mix_consistency_error':float(np.max(np.abs(removed-(mix-est)))) if support else 0.}
 rows.append(row);print(row,flush=True)
d={'cases':rows,'supported_cases':sum(x['support'] for x in rows),'median_removal_improvement_db':float(np.median([x['remove_improvement_db'] for x in rows])),'median_move_improvement_db':float(np.median([x['move_error_improvement_db'] for x in rows if x['move_error_improvement_db'] is not None])),'notes':'Real recordings selected from reserved source windows, combined at known timing; one kick high-pass and one saturate case. Targets are weak source-file labels. Exact null is a DSP invariant, not proof of acoustic separation.'}
(OUT/'native_mixture_metrics.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2),flush=True)
