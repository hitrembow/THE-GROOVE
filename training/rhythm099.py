"""Two user-facing instrument families. Aggregate patterns of real isolated
loops, preserving 1/32 microtiming and relative attack energy.
No raw pattern or source audio distributed."""
import sys,json,zipfile,collections,re,hashlib
from pathlib import Path
import numpy as np
from scipy import signal,ndimage
from sklearn.cluster import KMeans
from handdrum096 import read,SR
base=Path(sys.argv[1]);out=base/'research099'
rows=[];seen=set();zs={}
# Older original bank has source-specific folders and reliable class labels.
for r in json.load(open(base/'research093/private_split.json')):
 if r['cat'] not in (3,6,7) or r['seconds']<1.2 or r['pack'].startswith(('808','909')):continue
 rows.append((r['path'],r['name'],0 if r['cat']==3 else 1,r['split'],None))
for r in json.load(open(base/'research094/private_new_split.json')):
 if r['kind']=='shaker' and r['loop']:rows.append((r['path'],r['name'],0,r['split'],None))
# Whole instrument sessions kept together: training Conga/Djembe, validation
# Rebolo, held-out Akete. Hand Drum is a single family.
for r in json.load(open(base/'research097/private_inventory.json')):
 if r['loop']:rows.append((str(base/'upload/Percussion Hands Vol.1 (The Groove).zip'),r['name'],1,0 if r['class'] in ('Conga','Djembe') else 1 if r['class']=='Rebolo' else 3,r['bpm']))
records=collections.defaultdict(list);counts=collections.Counter();onsets=collections.Counter()
# priority for duplicate recordings in reserved splits
for path,name,c,s,hint in sorted(rows,key=lambda x:-x[3]):
 if path not in zs:zs[path]=zipfile.ZipFile(path)
 x=read(zs[path],name)
 if x.shape[-1]<SR*1.2:continue
 digest=hashlib.sha256(np.round(x/max(float(abs(x).max()),1e-8)*32767).astype('<i2').tobytes()).digest()
 if digest in seen:continue
 seen.add(digest);dur=x.shape[-1]/SR
 found=re.findall(r'(?<!\d)([6789]\d|1[0-9]\d|200)\s*[-_ ]?bpm',Path(name).stem,re.I)
 if not found:found=re.findall(r'(?:^|[_ -])([6789]\d|1[0-9]\d|200)(?:[_ -]|$)',Path(name).stem)
 bpm=float(hint or (found[0] if found else min((b*60/dur for b in (4,8,16,32) if 75<b*60/dur<170),key=lambda b:abs(b-126),default=0)))
 if bpm<=0:continue
 beats=dur*bpm/60;bars=round(beats/4)
 if not 1<=bars<=16 or abs(beats-bars*4)>.18:continue
 x=signal.resample_poly(x,1,2,axis=-1);x=x/max(float(abs(x).max()),1e-8)
 _,t,z=signal.stft(x,SR//2,nperseg=256,noverlap=192,axis=-1,boundary='zeros')
 p=np.sqrt(np.mean(abs(z)**2,axis=0));flux=np.maximum(0,np.diff(np.log1p(150*p),axis=1,prepend=0)).mean(0);e=np.sqrt(np.mean(p*p,axis=0))
 env=flux+.40*np.maximum(0,np.diff(e,prepend=0))/max(float(e.max()),1e-9);env=np.maximum(0,env-.58*ndimage.median_filter(env,size=17))
 peak,_=signal.find_peaks(env,distance=max(1,int(.018/(t[1]-t[0]))),prominence=max(.006,np.percentile(env,83)*.22),height=max(.009,np.percentile(env,70)*.45))
 if abs(x[:,:220]).max()>.08:peak=np.unique(np.r_[0,peak])
 if len(peak)<3:continue
 grid=t[peak]*bpm/60*8;slot=np.rint(grid).astype(int);micro=grid-slot
 gain=[]
 for q in peak:
  k=int(t[q]*SR/2);v=x[:,max(0,k-100):min(x.shape[-1],k+650)];gain.append(float(np.sqrt(np.mean(v*v))) if v.size else 0)
 gain=np.clip(np.array(gain)/max(np.percentile(gain,95),1e-8),.05,1)
 counts[c,s]+=1;onsets[c,s]+=len(peak)
 for bar in range(bars):
  g=np.zeros((32,3),'f4')
  for j,o,v in zip(slot,micro,gain):
   if bar*32<=j<(bar+1)*32 and v>g[j%32,2]:g[j%32]=[1,np.clip(o,-.46,.46),v]
  if g[:,0].sum()>=2:records[c,s].append(g)
for z in zs.values():z.close()
arrays=collections.defaultdict(list);metrics={}
for c,label in enumerate(('Shaker/Tambourine','Conga/Bongo')):
 x=np.stack(records[c,0]);f=np.concatenate([x[:,:,0],x[:,:,2]*.55,x[:,:,1]*x[:,:,0]*.15],axis=1)
 km=KMeans(n_clusters=8,n_init=12,random_state=99).fit(f)
 order=sorted(range(8),key=lambda k:-np.sum(km.labels_==k))
 for k in order:
  a=x[km.labels_==k];p=a[:,:,0].mean(0);den=np.maximum(a[:,:,0].sum(0),1)
  arrays['probability'].extend(p);arrays['offset'].extend((a[:,:,1]*a[:,:,0]).sum(0)/den);arrays['velocity'].extend((a[:,:,2]*a[:,:,0]).sum(0)/den);arrays['weight'].append(len(a)/len(x))
 diag={}
 for s in (1,2,3):
  if records[c,s]:
   t=np.stack(records[c,s]);u=np.concatenate([t[:,:,0],t[:,:,2]*.55,t[:,:,1]*t[:,:,0]*.15],axis=1);dist=km.transform(u).min(1)
   diag[str(s)]={'loops':counts[c,s],'bars':len(t),'median_cluster_distance':float(np.median(dist))}
 metrics[label]={'train_loops':counts[c,0],'train_bars':len(x),'train_onset_estimates':onsets[c,0],'cluster_sizes':[int(np.sum(km.labels_==k)) for k in order],'reserved_diagnostics':diag}
h=['#pragma once','// Aggregate statistics only: no recorded patterns or audio.','namespace groove { namespace rhythm099 {','inline constexpr int families=2,clusters=8,slots=32;']
for k,v in arrays.items():h.append('inline constexpr float '+k+'['+str(len(v))+']={'+','.join(f'{x:.7f}f' for x in v)+'};')
h.append('}}');(base/'TheGroove/src/RhythmFamilies099.h').write_text('\n'.join(h)+'\n')
json.dump(metrics,open(out/'rhythm_metrics.json','w'),indent=2);print(json.dumps(metrics,indent=2),flush=True)
