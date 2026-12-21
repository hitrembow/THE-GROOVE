"""Private real top-loop regression, no kick by user-verified selection.
Real one-shot used for Pattern Transfer, no stored audio or synthetic drums."""
import sys,json,struct,subprocess
from pathlib import Path
import numpy as np
from recognition093 import read
import zipfile
base=Path(sys.argv[1]).resolve();out=base/'research0101'
a=np.load(base/'research098/top_waves.npz');ids=['0','3','6','11','17','24','42','50','57','67','76','90']
with zipfile.ZipFile(base/'upload/Bongos.zip') as z:
 for name in z.namelist():
  if name.lower().endswith('.wav') and not name.startswith('__MACOSX') and 'loop' not in name.lower():
   shot=read(z,name)
   if 1000<shot.shape[1]<88200:break
p=subprocess.Popen([str(out/'build/actions0101_probe')],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
rows=[]
for k in ids:
 x=np.ascontiguousarray(a[k][:,:44100*4],dtype=np.float32);p.stdin.write(struct.pack('<III',x.shape[1],44100,shot.shape[1]));p.stdin.write(x.tobytes());p.stdin.write(np.ascontiguousarray(shot,dtype=np.float32).tobytes());p.stdin.flush()
 row=json.loads(p.stdout.readline());rows.append(row);print(k,row,flush=True)
p.stdin.close();assert p.wait()==0
m={'cases':len(rows),'exact_bypass':sum(x['bypass'] for x in rows),'finite_and_correct_transfer_length':sum(x['finite'] for x in rows),'grid_locks':sum(x['grid'] for x in rows),'unique_event_ids':sum(x['unique_ids'] for x in rows),'explicit_no_kick':sum(x['no_kick'] for x in rows),'remove_checks':sum(x['remove_checks'] for x in rows),'max_remove_error':max(x['max_remove_error'] for x in rows),'transfers':sum(x['transfers'] for x in rows),'others_supported':sum(x['others'] for x in rows),'deep_changed_output':sum(x['deep_changed'] for x in rows),'note':'Top loops no kick; not annotated stem recognition accuracy; arithmetic and actual audio smoke tests.'}
print(m);json.dump(m,open(out/'actions_metrics.json','w'),indent=2)
