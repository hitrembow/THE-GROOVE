"""Compiled engine comparison; identical fixed real-source paired mixtures."""
import json,sys,struct,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from family099 import NAMES
from handdrum096 import SR,match,stats
base=Path(sys.argv[1]).resolve();out=base/'research0102';tag=sys.argv[2];mode=int(sys.argv[3])
exe=out/'build'/('baseline_probe' if mode==0 else 'adaptive_probe');truth=json.load(open(out/f'{tag}_truth.json'))
# Materialize once; per worker array reads from shared immutable memory.
waves=np.load(out/f'{tag}_waves.npz');stems=np.load(out/f'{tag}_stems.npz')
data=[(waves[str(i)],stems[str(i)],truth['refs'][i],truth['bpm'][i]) for i in range(len(truth['refs']))]
waves.close();stems.close()
def run(inds):
 p=subprocess.Popen([str(exe),str(mode)],stdin=subprocess.PIPE,stdout=subprocess.PIPE);rows=[]
 for i in inds:
  a,t,ref,bpm=data[i];p.stdin.write(struct.pack('<IId',a.shape[-1],SR,bpm));p.stdin.write(np.asarray(a,dtype='<f4').tobytes());p.stdin.write(np.asarray(t,dtype='<f4').tobytes());p.stdin.flush()
  row=p.stdout.readline()
  if not row:raise RuntimeError('probe closed')
  rows.append((i,json.loads(row)));print(tag,mode,i,flush=True)
 p.stdin.close();assert p.wait()==0;return rows
rows=[]
with ThreadPoolExecutor(max_workers=5) as pool:
 for f in as_completed([pool.submit(run,list(range(len(data)))[j::5]) for j in range(5)]):rows.extend(f.result())
rows.sort();result={'cases':len(rows),'bypass_exact':sum(a['bypass_error']==0 for _,a in rows),'finite':sum(a['finite'] for _,a in rows),'median_runtime_ms':float(np.median([a['runtime_ms'] for _,a in rows])),'family':{}}
for k,name in enumerate(NAMES[:6]):
 total=np.zeros(3,'i8');snr=[];absents=0;corr=[];errors=[]
 for i,a in rows:
  ref=data[i][2];q=a['classes'][k];v,e=match(q['events'],ref[k]);total+=v;errors.extend(e)
  if q['present']:snr.append(q['snr']);corr.append(q['corr_error'])
  else:absents+=bool(q['events'])
 result['family'][name]={'event':stats(total,errors),'median_extraction_snr_db':float(np.median(snr)),'median_stereo_correlation_error':float(np.median(corr)),'negative_loops_with_markers':absents}
if tag.startswith('native_'):
 for v in result['family'].values():v.pop('event',None)
 result['note']='Intact isolated loop stems and known shot overlays; no annotated onsets. SNR and stereo correlation only.'
else:result['macro_f1']=float(np.mean([v['event']['f1'] for v in result['family'].values()]))
result['macro_extraction_snr_db']=float(np.mean([v['median_extraction_snr_db'] for v in result['family'].values()]))
json.dump(result,open(out/f'{tag}_native_{mode}.json','w'),indent=2);json.dump(rows,open(out/f'{tag}_native_{mode}_raw.json','w'));print(json.dumps(result,indent=2),flush=True)
