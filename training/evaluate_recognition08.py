"""Native end-to-end evaluation. Only actual reserved WAV recordings."""
import sys,json,struct,subprocess,collections,zipfile
from pathlib import Path
import numpy as np
from scipy import signal
from prepare_real08 import OUT,NAMES
from train_real import audio,mono_link
b=np.load(OUT/'index.npz');i=np.where(b['splits']==2)[0]
truth={b['names'][b['files'][k]]:int(b['labels'][k]) for k in i}
samples={}
for p in Path('../upload').glob('*.zip'):
 with zipfile.ZipFile(p) as z:
  for f in z.namelist():
   name=Path(f).name
   if name in truth and name not in samples and f.lower().endswith('.wav') and not f.startswith('__MACOSX'):
    sr,a=audio(z.read(f));samples[name]=(sr,mono_link(a))
mapping={3:0,11:0,12:0,4:1,10:2,13:3,5:4,6:5,7:6,2:7,14:8,15:9,16:10,17:11,18:12} # engine enum to common family
fam=lambda c:max(0,c-2)
def run(rows):
 raw=b''.join(struct.pack('<II',len(a),sr)+a.astype(np.float32).tobytes() for name,sr,a in rows)
 o=subprocess.check_output([sys.argv[1]],input=raw);pos=0;res=[]
 for name,sr,a in rows:
  n,=struct.unpack_from('<I',o,pos);pos+=4;p=np.frombuffer(o,dtype='<u4',offset=pos,count=2*n).reshape(n,2);pos+=8*n
  votes=collections.Counter(mapping.get(int(v),-1) for v in p[:,1]);pred=votes.most_common(1)[0][0] if n else -1
  res.append((name,pred,n,dict(votes),dict(collections.Counter(int(v) for v in p[:,1]))))
 return res
rows=[(n,sr,a) for n,(sr,a) in samples.items()]
result=run(rows);stats=collections.defaultdict(list)
subtypes=collections.defaultdict(list)
for name,pred,n,votes,raw in result:
 stats[NAMES[truth[name]]].append(pred==fam(truth[name]))
 if truth[name] in (0,1):
  label=max(raw,key=raw.get) if raw else -1
  subtypes[NAMES[truth[name]]].append(label==(11 if truth[name]==0 else 12))
kickrows=[]
for name,(sr,a) in samples.items():
 if truth[name]!=9:continue
 for mode in ['original','highpass_100','highpass_170','lowpass_350','saturated','pitch_down']:
  x=a
  if mode=='highpass_100':x=signal.sosfilt(signal.butter(2,100,fs=sr,btype='high',output='sos'),a)
  elif mode=='highpass_170':x=signal.sosfilt(signal.butter(2,170,fs=sr,btype='high',output='sos'),a)
  elif mode=='lowpass_350':x=signal.sosfilt(signal.butter(2,350,fs=sr,btype='low',output='sos'),a)
  elif mode=='saturated':x=np.tanh(a*3.0)
  elif mode=='pitch_down':x=np.interp(np.arange(int(len(a)*1.12))/1.12,np.arange(len(a)),a)
  kickrows.append((mode,sr,x))
ks=collections.defaultdict(list)
for mode,pred,n,votes,raw in run(kickrows):ks[mode].append(pred==7)
d={'full_file_count':len(result),'file_majority_family_accuracy':sum(sum(v) for v in stats.values())/len(result),'by_class':{k:{'support':len(v),'accuracy':float(np.mean(v))} for k,v in stats.items()},'exact_hat_subtype_file_majority':{k:{'support':len(v),'accuracy':float(np.mean(v))} for k,v in subtypes.items()},'kick_transform_tests':{k:{'support':len(v),'accuracy':float(np.mean(v))} for k,v in ks.items()},'notes':'End-to-end native whole-file onset detection and recognition; weak labels at file level. Kick transforms are processed versions of heldout real 808/909 recordings.'}
(OUT/'native_recognition_metrics.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
