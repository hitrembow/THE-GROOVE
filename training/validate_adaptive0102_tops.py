"""User-confirmed original kick-free top loops; NO labels for other classes."""
import sys,json,struct,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
base=Path(sys.argv[1]).resolve();out=base/'research0102';tag=sys.argv[2];split=int(sys.argv[3])
a=np.load(base/'research098/top_waves.npz');inv=json.load(open(base/'research098/private_inventory.json'));rows=[r for r in inv if r['split']==split]
# Original 44.1k PCM as stored in prior private audit, not recombined/cropped.
data={r['id']:a[str(r['id'])] for r in rows}
def worker(inds):
 p=subprocess.Popen([str(out/'build/top_probe'),sys.argv[4] if len(sys.argv)>4 else '2'],stdin=subprocess.PIPE,stdout=subprocess.PIPE);res=[]
 for r in inds:
  x=data[r['id']];p.stdin.write(struct.pack('<II',x.shape[-1],44100));p.stdin.write(np.ascontiguousarray(x,dtype='<f4').tobytes());p.stdin.flush()
  row=p.stdout.readline()
  if not row:raise RuntimeError('probe closed')
  res.append(json.loads(row));print(r['id'],res[-1],flush=True)
 p.stdin.close();assert p.wait()==0;return res
z=[]
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in as_completed([pool.submit(worker,rows[j::4]) for j in range(4)]):z.extend(f.result())
r={'original_loops':len(z),'legacy_gate_positive':sum(x['gate'] for x in z),'legacy_with_false_kick':sum(x['base_kick']>0 for x in z),'candidate_with_false_kick':sum(x['candidate_kick']>0 for x in z),'exact_bypass':sum(x['exact'] for x in z),'finite':sum(x['finite'] for x in z),'note':'User-confirmed kick-free original top loops, no other instrument labels or stem truth.'}
json.dump(r,open(out/f'{tag}_top_validation.json','w'),indent=2);print(r,flush=True)
