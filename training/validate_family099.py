"""Compiled grouped engine evaluation with aligned known source stems.
Real shot arrangements are controlled mixtures, not human-labelled commercial loops."""
import sys,json,struct,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from family099 import group,NAMES
from handdrum096 import get_pools,SR,match,stats
from kick098 import transform
base=Path(sys.argv[1]);out=base/'research099'
def build():
 p,_=get_pools(base,out);rng=np.random.default_rng(991401);G={k:[] for k in range(6)}
 for k,vs in p[3].items():
  if group(k)<6:G[group(k)].extend(vs)
 n=int(8*60/128*SR);beat=60/128*SR;results=[]
 for i in range(48):
  a=np.zeros((6,2,n),'f4');refs=[[] for _ in range(6)]
  # Repeat each instrument as both isolated and layer; vary co-occurrence.
  primary=i%6;cs=[primary]+list(rng.choice([k for k in range(6) if k!=primary],int(rng.integers(1,5)),replace=False))
  for k in cs:
   w=transform(G[k][rng.integers(len(G[k]))],rng,int(rng.integers(5)))
   if k==0:slots=np.arange(0,32,4)
   elif k==1:slots=np.arange(2,32,4) if i%2 else np.arange(0,32,2)
   elif k==2:slots=np.arange(0,32,2)
   elif k==3:slots=np.array([4,12,20,28]) if i%2 else np.array([4,10,12,19,20,28])
   else:slots=np.sort(rng.choice(np.arange(32),int(rng.integers(5,15)),replace=False))
   # Real sample attacks are aligned to known placement, maintain tails and stereo.
   for j in slots:
    pos=max(0,min(n-64,int(j*beat/4+rng.uniform(-.014,.016)*SR)))
    l=min(w.shape[1],n-pos);gain=10**(rng.uniform(-13,2)/20)
    a[k,:,pos:pos+l]+=w[:,:l]*gain;refs[k].append(pos)
  mix=a.sum(0);scale=max(float(abs(mix).max()),1.e-6);results.append((mix/scale,a/scale,refs))
 return results
def work(data):
 p=subprocess.Popen([str(out/'family099_probe')],stdin=subprocess.PIPE,stdout=subprocess.PIPE);res=[]
 for i,(a,t,refs) in data:
  p.stdin.write(struct.pack('<II',a.shape[-1],SR));p.stdin.write(np.asarray(a,dtype='<f4').tobytes());p.stdin.write(np.asarray(t,dtype='<f4').tobytes());p.stdin.flush()
  row=p.stdout.readline()
  if not row:raise RuntimeError('probe closed')
  res.append((i,json.loads(row),refs));print('case',i,flush=True)
 p.stdin.close();p.wait();assert p.returncode==0
 return res
d=build();rows=[]
with ThreadPoolExecutor(max_workers=5) as pool:
 for f in as_completed([pool.submit(work,list(enumerate(d))[j::5]) for j in range(5)]):rows.extend(f.result())
outm={}
for path in ('legacy','candidate'):
 r={'bypass_exact':sum(a[path]['bypass']==0 for _,a,_ in rows),'finite':sum(a[path]['finite'] for _,a,_ in rows),'family':{}}
 for k,name in enumerate(NAMES[:6]):
  total=np.zeros(3,'i8');snr=[];absents=0;corr=[]
  for _,a,ref in rows:
   q=a[path]['classes'][k];v,_=match(q['events'],ref[k]);total+=v
   if q['present']:snr.append(q['snr']);corr.append(q['corr_error'])
   else:absents+=bool(q['events'])
  r['family'][name]={'event':stats(total),'median_extraction_snr_db':float(np.median(snr)),'median_stereo_correlation_error':float(np.median(corr)),'negative_loops_with_markers':absents}
 outm[path]=r
json.dump(outm,open(out/'compiled_family_metrics.json','w'),indent=2);print(json.dumps(outm,indent=2),flush=True)
