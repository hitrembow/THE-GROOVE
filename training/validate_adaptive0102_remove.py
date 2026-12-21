"""Fixed held-out paired mixture subset; removal projection and neighbour
retention, not human listening scores. All six instrument families."""
import sys,json,struct,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from family099 import NAMES
base=Path(sys.argv[1]).resolve();out=base/'research0102';mode=int(sys.argv[2])
w=np.load(out/'test_waves.npz');s=np.load(out/'test_stems.npz');truth=json.load(open(out/'test_truth.json'))
# Predeclared first forty cases of final set, no cherry-picking.
data=[(w[str(i)],s[str(i)],truth['bpm'][i]) for i in range(40)]
def work(inds):
 p=subprocess.Popen([str(out/'build/remove_probe'),str(mode)],stdin=subprocess.PIPE,stdout=subprocess.PIPE);rows=[]
 for i in inds:
  a,t,bpm=data[i];p.stdin.write(struct.pack('<IId',a.shape[-1],44100,bpm));p.stdin.write(np.asarray(a,dtype='<f4').tobytes());p.stdin.write(np.asarray(t,dtype='<f4').tobytes());p.stdin.flush()
  row=p.stdout.readline()
  if not row:raise RuntimeError('probe closed')
  rows.append(json.loads(row));print(mode,i,flush=True)
 p.stdin.close();assert p.wait()==0;return rows
rows=[]
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in as_completed([pool.submit(work,list(range(len(data)))[j::4]) for j in range(4)]):rows.extend(f.result())
r={}
for k,n in enumerate(NAMES[:6]):
 a=np.array([v[k]['metrics'] for v in rows if v[k]['present']]);r[n]={'cases':len(a),'precision':np.median(a[:,0],axis=0).tolist(),'deep':np.median(a[:,1],axis=0).tolist()}
json.dump({'metric_order':['target_amplitude_projection_remaining','other_amplitude_projection_retained','other_error_snr_db'],'families':r},open(out/f'remove_{mode}.json','w'),indent=2);print(r,flush=True)
