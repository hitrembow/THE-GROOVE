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
def work(probe,inds):
 p=subprocess.Popen([str(out/'build'/probe)],stdin=subprocess.PIPE,stdout=subprocess.PIPE);res=[]
 for i in inds:
  a,t,refs=data[i];p.stdin.write(struct.pack('<II',a.shape[-1],SR));p.stdin.write(np.asarray(a,dtype='<f4').tobytes());p.stdin.write(np.asarray(t,dtype='<f4').tobytes());p.stdin.flush()
  row=p.stdout.readline()
  if not row:raise RuntimeError('probe closed')
  res.append((i,json.loads(row)['candidate'],refs));print(probe,i,flush=True)
 p.stdin.close();assert p.wait()==0;return probe,res
rows={k:[] for k in ('base_probe','candidate_probe')}
with ThreadPoolExecutor(max_workers=6) as pool:
 for f in as_completed([pool.submit(work,k,list(range(30))[j::3]) for k in rows for j in range(3)]):
  k,q=f.result();rows[k].extend(q)
result={}
for key,rs in rows.items():
 r={'bypass_exact':sum(a['bypass']==0 for _,a,_ in rs),'finite':sum(a['finite'] for _,a,_ in rs),'family':{}}
 for k,name in enumerate(NAMES[:6]):
  total=np.zeros(3,'i8');snr=[];absents=0;corr=[]
  for _,a,ref in rs:
   q=a['classes'][k];v,_=match(q['events'],ref[k]);total+=v
   if q['present']:snr.append(q['snr']);corr.append(q['corr_error'])
   else:absents+=bool(q['events'])
  r['family'][name]={'event':stats(total),'median_extraction_snr_db':float(np.median(snr)),'median_stereo_correlation_error':float(np.median(corr)),'negative_loops_with_markers':absents}
 result[key]=r
json.dump(result,open(out/'mixed_model_compare.json','w'),indent=2);print(json.dumps(result,indent=2),flush=True)
