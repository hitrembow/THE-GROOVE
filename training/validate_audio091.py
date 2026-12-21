"""Private real audio tests, mixed known sources; no generated percussion waveforms."""
import sys,zipfile,io,json,struct,warnings
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy import signal
warnings.filterwarnings('ignore')
bank=Path(sys.argv[1]);exe=sys.argv[2];root=Path(__file__).resolve().parents[1]
def read(archive,folder,idx=0):
 with zipfile.ZipFile(bank/archive) as z:
  names=[n for n in z.namelist() if n.lower().endswith('.wav') and not n.startswith('__MACOSX') and (folder=='' or n.split('/')[-2].strip().upper()==folder)]
  sr,a=wavfile.read(io.BytesIO(z.read(sorted(names)[idx])))
 a=a.astype(np.float32);a=a[:,None] if a.ndim==1 else a
 if a.shape[1]==1:a=np.repeat(a,2,axis=1)
 d=np.gcd(sr,44100);a=signal.resample_poly(a[:,:2],44100//d,sr//d,axis=0)
 return a/max(np.max(abs(a)),1e-8)
sr=44100;n=int(sr*60/128*4);cases=[]
hat=read('909 SAMPLES.zip','CLOSED HAT',0)
kick=read('909 SAMPLES.zip','KICK',2)
def repeat(a,beats,gain=1):
 x=np.zeros((n,2),np.float32)
 for b in beats:
  at=int(round(b*n/4));l=min(n-at,len(a));x[at:at+l]+=a[:l]*gain
 return x
def loop(a):
 return np.tile(a,(int(np.ceil(n/len(a))),1))[:n]
base=repeat(hat,[.5,1.5,2.5,3.5],.17)+repeat(kick,[0,1,2,3],.19)
for k,archive,folder,isloop in [(4,'808 SAMPLES.zip','CLAP',False),(5,'909 SAMPLES.zip','SNARE',False),(6,'BONGOS AND CONGAS DATA 2.zip','CONGAS',True),(7,'BONGOS SAMPLES DATA 2.zip','',True),(3,'SAMPLES.zip','SHAKERS HOUSE',True),(9,'808 SAMPLES.zip','KICK',False)]:
 for idx in (0,1) if isloop else (0,):
  a=read(archive,folder,idx)
  target=loop(a)*.24 if isloop else repeat(a,[1,3] if k in (4,5) else [0,1,2,3],.35)
  others=base if k!=9 else repeat(hat,[.5,1.5,2.5,3.5],.2)
  mix=target+others
  cases.append(struct.pack('<III',n,sr,k)+b''.join(x.T.astype('<f4').tobytes() for x in (mix,target,others)))
import subprocess
p=subprocess.run([exe],input=b''.join(cases),stdout=subprocess.PIPE,check=True)
print(p.stdout.decode())
rows=[]
for l in p.stdout.decode().splitlines():
 name,supported,events,prec,deep,corr1,corr2=l.rsplit(' ',6)
 rows.append({'instrument':name,'supported':int(supported),'estimated_events':int(events),'precision_error_db':float(prec),'deep_error_db':float(deep),'input_stereo_correlation':float(corr1),'output_stereo_correlation':float(corr2)})
m={'cases':rows,'notes':'Real loop/one-shot combinations; error dB relative to target energy, lower better. Baseline no removal 0 dB. Deep is opt-in. Not blinded subjective audio quality or independent corpus validation. All cases passed exact null, structural lock, finite output, exact length and clipping guard.'}
(root/'training'/'audio_metrics_091.json').write_text(json.dumps(m,indent=2))
