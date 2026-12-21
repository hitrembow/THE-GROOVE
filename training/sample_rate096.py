"""Resampled authentic heldout loop excerpts: sample-rate detection consistency."""
import json,sys,struct,subprocess
from pathlib import Path
import numpy as np
from scipy import signal
from handdrum096 import match,stats,SR
base=Path(sys.argv[1]);out=base/'research096';W=np.load(out/'waves3.npz');gt=json.load(open(out/'truth3.json'));result={}
for sr,mode in [(44100,'--096'),(48000,'--096-48'),(96000,'--096-96')]:
 p=subprocess.Popen([str(out/'groove_cli096_sr'),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE);total=np.zeros(3,np.int64);errs=[]
 for i in range(12):
  w=W[str(i)];g=np.gcd(sr,SR);a=signal.resample_poly(w,sr//g,SR//g,axis=1).astype(np.float32) if sr!=SR else w
  p.stdin.write(struct.pack('<I',a.shape[1]));p.stdin.write(np.ascontiguousarray(a,dtype='<f4').tobytes());p.stdin.flush();n=struct.unpack('<I',p.stdout.read(4))[0];hits=np.frombuffer(p.stdout.read(n*4),dtype='<u4');hits=np.round(hits.astype(np.float64)*SR/sr).astype(int);v,e=match(hits,gt['truth'][i]);total+=v;errs.extend(e)
 p.stdin.close();p.wait();result[str(sr)]=stats(total,errs)
json.dump({'loops':12,'controlled':result,'note':'Same authentic loop audio resampled, not independent samples.'},open(out/'sample_rate_metrics.json','w'),indent=2);print(result)
