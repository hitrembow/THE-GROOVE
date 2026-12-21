"""Portable functional tests with real top loops and real one shots."""
import sys,json,struct,subprocess
from pathlib import Path
import numpy as np
from handdrum096 import get_pools,SR
base=Path(sys.argv[1]);out=base/'research099'
p,_=get_pools(base,out);shot=p[3]['old7'][0].astype('f4');shot/=max(float(abs(shot).max()),1.e-6)
w=np.load(base/'research098/waves3.npz');g=json.load(open(base/'research098/truth3.json'));ids=[i for i,m in enumerate(g['meta']) if m['kind']=='real_top_no_kick'][::3]
proc=subprocess.Popen([str(out/'actions099_probe')],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
rows=[]
for i in ids:
 a=w[str(i)];proc.stdin.write(struct.pack('<III',a.shape[-1],SR,shot.shape[-1]));proc.stdin.write(a.astype('<f4').tobytes());proc.stdin.write(shot.astype('<f4').tobytes());proc.stdin.flush()
 line=proc.stdout.readline()
 if not line:raise RuntimeError('probe closed unexpectedly')
 r=json.loads(line);rows.append(r);print(i,r,flush=True)
proc.stdin.close();proc.wait();assert proc.returncode==0
result={'loops':len(rows),'bypass_exact':sum(r['bypass'] for r in rows),'finite':sum(r['finite'] for r in rows),'grid_lock_all':sum(r['grid'] for r in rows),'other_markers_preserved':sum(r['other_markers'] for r in rows),'precision_remove_checks':sum(r['remove_checks'] for r in rows),'max_precision_remove_error':max(r['max_remove_error'] for r in rows),'transfer_nonempty':sum(r['transfer'] for r in rows),'manual_moves':sum(r['moved'] for r in rows),'generate_finite':sum(r['generate_finite'] for r in rows)}
json.dump(result,open(out/'actions_metrics.json','w'),indent=2);print(result,flush=True)
