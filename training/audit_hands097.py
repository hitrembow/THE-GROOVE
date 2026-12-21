import os,sys,zipfile,collections,io,hashlib,json,re
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.io import wavfile
sys.path.insert(0,'TheGroove/training')
from recognition093 import read,stream_detect,SR
import subprocess
Z=zipfile.ZipFile('upload/Percussion Hands Vol.1 (The Groove).zip')
cli=subprocess.Popen(['research095/groove_cli095','--detect-default'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
rows=[];waves={};matchcounts=collections.Counter();dupes=collections.Counter();seen={};hist=collections.Counter()
for f in sorted(Z.namelist()):
 if not f.lower().endswith('.wav') or f.startswith('__MACOSX/'):continue
 parts=f.split('/');typ=parts[-2].rstrip('s');isloop=parts[-3]=='Loops';a=read(Z,f);raw=hashlib.sha256(np.round(a/max(abs(a).max(),1e-8)*32767).astype('<i2').tobytes()).hexdigest()
 p=stream_detect(cli,a)
 # A separate high-resolution spectral flux pick on isolated audio.
 N=512;hop=110;w=np.pad(a,((0,0),(N//2,N//2)));v=np.lib.stride_tricks.sliding_window_view(w,N,axis=1)[:,::hop,:]
 spec=np.sqrt((abs(fft.rfft(v*np.hanning(N).astype(np.float32),axis=-1))**2).mean(0))
 spec=np.log1p(spec/(np.percentile(spec,85,axis=0)+max(spec.max()*.0005,1e-9)))
 flux=np.maximum(np.diff(spec,axis=0,prepend=0),0).mean(1)
 baseline=signal.medfilt(flux,21); pk=signal.find_peaks(flux-baseline,distance=7,prominence=max(.008,float(np.quantile(flux,.9))*.12),height=max(.009,float(np.quantile(flux,.90))*.22))[0]*hop
 # Shift peak to nearby earlier acoustic attack. Onsets only from the isolated stem.
 envelope=np.sqrt(np.mean(a*a,axis=0));env=np.sqrt(np.convolve(envelope**2,np.ones(96)/96,mode='same')); emax=env.max()
 picks=[]
 for k in pk:
  if env[max(0,k-220):min(len(env),k+450)].max()<emax*.018:continue
  start=max(0,k-550);end=min(len(env),k+110);seg=env[start:end];q=np.flatnonzero(seg>=max(.08*seg.max(),emax*.008))
  if len(q): picks.append(max(0,start+int(q[0])))
 # Use generic detector onset if corroborated; unmatched flux stays weak-positive, not guaranteed true.
 cand=sorted([(int(q),2) for q in p]+[(int(q),1) for q in picks]);groups=[]
 for t,k in cand:
  if groups and t-groups[-1][0][0]<int(.023*SR):groups[-1].append((t,k))
  else:groups.append([(t,k)])
 ref=[];confidence=[]
 for g in groups:
  v1=[t for t,k in g if k==1];v2=[t for t,k in g if k==2]
  # detected by both, or generic-only (fewer spurious tail triggers); flux-only if sufficiently prominent.
  if v2: t=v2[0];c=.95 if v1 else .58
  else:
   t=v1[0];c=.38
  ref.append(t);confidence.append(c)
 if len(ref)==0:
  q=np.flatnonzero(env>=emax*.04)
  if len(q):ref=[int(q[0])];confidence=[.5]
 bpm=re.search(r'_(\d+)_loop',f);bpm=int(bpm[1]) if bpm else None
 row={'id':len(rows),'name':f,'class':typ,'loop':isloop,'bpm':bpm,'samples':a.shape[1],'sha':raw,'ref':ref,'conf':confidence,'generic_n':len(p),'flux_n':len(picks),'duplicate_of':seen.get(raw)}
 if raw in seen:dupes[typ]+=1
 else:seen[raw]=row['id']
 rows.append(row);waves[str(row['id'])]=a
 print(typ,'loop' if isloop else 'shot',row['id'],len(ref),len(p),len(picks),flush=True) if len(rows)%30==0 else None
cli.stdin.close();cli.wait()
np.savez('research097/clean.npz',**waves)
# Match first sound of each short shot to actual loop recording by normalized waveform correlation.
# At 11025 Hz; identical waveform (or nearly identical) matches only, not timbre similarity.
for typ in sorted(set(r['class'] for r in rows)):
 loops=[r for r in rows if r['class']==typ and r['loop']]
 shots=[r for r in rows if r['class']==typ and not r['loop']]
 ls=[signal.resample_poly(waves[str(r['id'])].mean(0),1,4).astype(np.float32) for r in loops]
 for r in shots:
  w=signal.resample_poly(waves[str(r['id'])].mean(0),1,4).astype(np.float32)
  # first 75ms after initial attack, for short shots or actual fills.
  onset=r['ref'][0]//4 if r['ref'] else 0
  template=w[onset:onset+827].copy()
  if len(template)<300:continue
  template-=template.mean(); norm=np.linalg.norm(template);best=(0,None,None)
  if norm<1e-6:continue
  for rr,x in zip(loops,ls):
   n=len(template);s=signal.fftconvolve(x,template[::-1],mode='valid')
   cs=np.r_[0,np.cumsum(x,dtype=np.float64)];cq=np.r_[0,np.cumsum(x*x,dtype=np.float64)]
   en=np.sqrt(np.maximum(cq[n:]-cq[:-n]-(cs[n:]-cs[:-n])**2/n,1e-9))*norm
   k=int(np.argmax(abs(s/en)));v=float(abs(s[k]/en[k]))
   if v>best[0]:best=(v,rr['id'],k*4)
  r['waveform_match']={'correlation':best[0],'loop':best[1],'sample':best[2]}
  matchcounts[typ,'>=.85' if best[0]>=.85 else '<.85']+=1
# Exact duplicate groups stay in same instrument split; cross-category duplicates would be quarantined.
by=collections.defaultdict(list)
for r in rows:by[r['sha']].append(r)
assert all(len(set(r['class'] for r in grp))==1 for grp in by.values())
json.dump(rows,open('research097/private_inventory.json','w'))
counts={}
for typ in sorted(set(r['class'] for r in rows)):
 r=[a for a in rows if a['class']==typ]; counts[typ]={'loops':sum(a['loop'] for a in r),'one_shots_and_fills':sum(not a['loop'] for a in r),'duration_s':round(sum(a['samples'] for a in r)/SR,2),'duplicates':dupes[typ],'proxy_events':sum(len(a['ref']) for a in r),'consensus_events':sum(sum(c>.9 for c in a['conf']) for a in r),'correlation_85':matchcounts[typ,'>=.85']}
print(counts,flush=True)
json.dump(counts,open('research097/audit.json','w'),indent=2)
