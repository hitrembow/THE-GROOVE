"""Learn recurrent rhythmic families from licensed real loops; exports only aggregate statistics.
Run: python training/learn_patterns091.py ../recovered
No audio is written or distributed. Weak folder labels; timing/velocity are estimates from WAV.
"""
import sys, zipfile, re, hashlib, io, warnings, json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy import signal, ndimage
from sklearn.cluster import KMeans
warnings.filterwarnings('ignore',category=wavfile.WavFileWarning)
root=Path(__file__).resolve().parents[1]
seen=set(); records=[[],[],[]]; sources=[0]*3; events=[0]*3; rejected=0; duplicates=0
for zpath in sorted(Path(sys.argv[1]).glob('*.zip')):
 with zipfile.ZipFile(zpath) as z:
  for name in z.namelist():
   if not name.lower().endswith('.wav') or name.startswith('__MACOSX') or Path(name).name.startswith('._'):continue
   folder=name.split('/')[-2].strip().lower()
   if zpath.name=='BONGOS SAMPLES DATA 2.zip':c=2
   elif folder in ['conga','congas']:c=1
   elif folder=='bongos':c=2
   elif folder.startswith('shaker'):c=0
   else:continue
   if zpath.name in ('808 SAMPLES.zip','909 SAMPLES.zip'):continue
   try:sr,a=wavfile.read(io.BytesIO(z.read(name)))
   except Exception:rejected+=1;continue
   if len(a)/sr<1.2:continue
   key=hashlib.sha256(a.tobytes()+str(sr).encode()).digest()
   if key in seen:duplicates+=1;continue
   seen.add(key)
   a=a.astype(np.float32);a=a[:,None] if a.ndim==1 else a
   a=a[:,np.argmax(np.mean(a*a,axis=0))];a/=max(np.max(abs(a)),1e-10)
   dur=len(a)/sr
   stem=Path(name).stem
   found=re.findall(r'(?<!\d)([6789]\d|1[0-9]\d|200)\s*[-_ ]?bpm',stem,re.I)
   if not found:found=re.findall(r'(?:^|[_ -])([6789]\d|1[0-9]\d|200)(?:[_ -]|$)',stem)
   bpm=float(found[0]) if found else min((b*60/dur for b in (4,8,16,32) if 70<b*60/dur<170),key=lambda b:abs(b-126),default=0)
   if bpm<=0:rejected+=1;continue
   beats=dur*bpm/60;bars=round(beats/4)
   if bars<1 or bars>16 or abs(beats-bars*4)>.32:rejected+=1;continue
   # Analysis at common sample rate; spectral flux + energy detector.
   x=signal.resample_poly(a,22050//np.gcd(sr,22050),sr//np.gcd(sr,22050))
   f,t,Z=signal.stft(x,22050,nperseg=256,noverlap=192,boundary='zeros')
   p=np.abs(Z);flux=np.maximum(0,np.diff(np.log1p(150*p),axis=1,prepend=0)).mean(0)
   e=np.sqrt(np.mean(p*p,axis=0));env=flux+.40*np.maximum(0,np.diff(e,prepend=0))/max(np.max(e),1e-9)
   base=ndimage.median_filter(env,size=17);env=np.maximum(0,env-.58*base)
   peaks,_=signal.find_peaks(env,distance=max(1,int(.023/(t[1]-t[0]))),prominence=max(.006,np.percentile(env,83)*.22),height=max(.009,np.percentile(env,70)*.45))
   # boundary onset, if actually energetic
   if np.max(abs(x[:220]))>.08:peaks=np.unique(np.r_[0,peaks])
   if len(peaks)<3:rejected+=1;continue
   grid=t[peaks]*bpm/60*4
   slot=np.rint(grid).astype(int);micro=grid-slot
   gains=[]
   for peak in peaks:
    k=int(t[peak]*22050);clip=x[max(0,k-100):min(len(x),k+650)]
    gains.append(np.sqrt(np.mean(clip**2)) if len(clip) else 0)
   gains=np.array(gains);gains=np.clip(gains/max(np.percentile(gains,95),1e-8),.08,1)
   sources[c]+=1;events[c]+=len(peaks)
   for bar in range(bars):
    g=np.zeros((16,3),float)
    for s,o,v in zip(slot,micro,gains):
     if bar*16<=s<(bar+1)*16:
      j=s%16
      if v>g[j,2]:g[j]=[1,np.clip(o,-.46,.46),v]
    if g[:,0].sum()>=2:records[c].append(g)
# Recurrence clusters: aggregate rather than export any individual performance.
out=['#pragma once','// Aggregate timing and dynamics from licensed real loops; no WAV or individual recording.','namespace groove { namespace rhythm091 {','inline constexpr int families=3, clusters=6;']
stats={}
arrays={k:[] for k in ('probability','offset','velocity','weight')}
for i,rs in enumerate(records):
 if len(rs)<6:raise RuntimeError('Insufficient loop data '+str(i))
 X=np.stack(rs);fit=np.concatenate((X[:,:,0],X[:,:,2]*.55),axis=1)
 km=KMeans(n_clusters=6,n_init=12,random_state=91).fit(fit)
 order=sorted(range(6),key=lambda k:-np.sum(km.labels_==k))
 for k in order:
  data=X[km.labels_==k];p=data[:,:,0].mean(0)
  denom=np.maximum(data[:,:,0].sum(0),1)
  arrays['probability'].extend(p)
  arrays['offset'].extend((data[:,:,1]*data[:,:,0]).sum(0)/denom)
  arrays['velocity'].extend((data[:,:,2]*data[:,:,0]).sum(0)/denom)
  arrays['weight'].append(len(data)/len(X))
 stats[['Shaker','Conga','Bongo'][i]]={'unique_loops':sources[i],'onset_estimates':events[i],'bars':len(rs),'cluster_sizes':[int(np.sum(km.labels_==k)) for k in order]}
for name,v in arrays.items():
 out.append('inline constexpr float '+name+'['+str(len(v))+']={' + ','.join(f'{x:.7f}f' for x in v)+'};')
out.append('}}')
(root/'src'/'RhythmFamilies091.h').write_text('\n'.join(out)+'\n')
metrics={'loop_families':stats,'duplicates':duplicates,'rejected_or_unaligned':rejected,'notes':'Aggregate recurrence clusters of labelled real loops; automated timing and relative energy estimates, not MIDI velocity. Not independent validation of musical quality.'}
(root/'training'/'rhythm_metrics_091.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
