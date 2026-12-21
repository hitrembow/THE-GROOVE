"""Fresh arrangements of real sources from the historical reserved source
split. Paired known mixtures (not manually annotated real commercial loops).
Both model candidates see exactly the same material. No WAV files exported."""
import sys,json,struct,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from family099 import group,NAMES
from handdrum096 import get_pools,SR,match,stats
from kick098 import transform
base=Path(sys.argv[1]).resolve();out=base/'research0101'
p,_=get_pools(base,out);rng=np.random.default_rng(20261222);G={k:[] for k in range(6)}
for k,vs in p[3].items():
 if group(k)<6:G[group(k)].extend(vs)
n=int(4*60/128*SR);beat=60/128*SR;data=[]
for i in range(30):
 a=np.zeros((6,2,n),'f4');refs=[[] for _ in range(6)]
 primary=i%6;cs=[primary]+list(rng.choice([k for k in range(6) if k!=primary],int(rng.integers(1,5)),replace=False))
 for k in cs:
  w=transform(G[k][rng.integers(len(G[k]))],rng,int(rng.integers(5)))
  if k==0:slots=np.arange(0,16,4)
  elif k==1:slots=np.arange(2,16,4) if i%2 else np.arange(0,16,2)
  elif k==2:slots=np.arange(0,16,2)
  elif k==3:slots=np.array([4,12]) if i%2 else np.array([4,10,12,15])
  else:slots=np.sort(rng.choice(np.arange(16),int(rng.integers(4,10)),replace=False))
  for j in slots:
   pos=max(0,min(n-64,int(j*beat/4+rng.uniform(-.014,.016)*SR)))
   l=min(w.shape[1],n-pos);gain=10**(rng.uniform(-13,2)/20);a[k,:,pos:pos+l]+=w[:,:l]*gain;refs[k].append(pos)
 mix=a.sum(0);scale=max(float(abs(mix).max()),1.e-6);data.append((mix/scale,a/scale,refs))
def work(inds):
 p=subprocess.Popen([str(out/'build/deep_pair_probe')],stdin=subprocess.PIPE,stdout=subprocess.PIPE);res=[]
 for i in inds:
  a,t,refs=data[i];p.stdin.write(struct.pack('<II',a.shape[-1],SR));p.stdin.write(np.asarray(a,dtype='<f4').tobytes());p.stdin.write(np.asarray(t,dtype='<f4').tobytes());p.stdin.flush()
  row=p.stdout.readline()
  if not row:raise RuntimeError('probe closed')
  res.append(json.loads(row));print(i,flush=True)
 p.stdin.close();assert p.wait()==0;return res
rows=[]
with ThreadPoolExecutor(max_workers=5) as pool:
 for f in as_completed([pool.submit(work,list(range(30))[j::5]) for j in range(5)]):rows.extend(f.result())
outm={}
for k,name in enumerate(('Clap/Snare','Conga/Bongo')):
 q=np.array([r[k]['metrics'] for r in rows if r[k]['present']])
 outm[name]={'cases':len(q),'precision_median':[float(v) for v in np.median(q[:,0],axis=0)],'deep_median':[float(v) for v in np.median(q[:,1],axis=0)],'metric_order':['target_projection_remaining','other_projection_retained','desired_other_error_SNR_dB']}
print(outm);json.dump(outm,open(out/'deep_pair_metrics.json','w'),indent=2)
