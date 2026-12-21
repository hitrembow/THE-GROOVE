"""Compiled 099 kick gate diagnostic on reused historical cases."""
import sys,json,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from evaluate098 import send,full_stats
base=Path(sys.argv[1]);out=base/'research099';prior=base/'research098'
g=json.load(open(prior/'truth3.json'))
old=json.load(open(prior/'full_raw.json'));ids=sorted(map(int,old))
def work(ids):
 arcs=[np.load(prior/f'{k}3.npz') for k in ('waves','kick','other')];p=subprocess.Popen([str(out/'kick099_probe')],stdin=subprocess.PIPE,stdout=subprocess.PIPE);res={}
 for j in ids:
  res[j]=send(p,*(w[str(j)] for w in arcs));print('case',j,flush=True)
 p.stdin.close();p.wait();assert p.returncode==0
 return res
r={}
with ThreadPoolExecutor(max_workers=5) as pool:
 for f in as_completed([pool.submit(work,ids[j::5]) for j in range(5)]):r.update(f.result())
json.dump(r,open(out/'kick_full_raw.json','w'));m=full_stats(g,r);json.dump(m,open(out/'kick_full_metrics.json','w'),indent=2);print(json.dumps(m['all'],indent=2),flush=True)
