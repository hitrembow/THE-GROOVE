"""Private real source variants. Split by exact decoded source; not independent sample-pack validation.
Candidate weight selection must use held-out validation, not training accuracy.
"""
import sys,zipfile,io,hashlib,os,json,re,warnings
from pathlib import Path
import numpy as np
from scipy import signal,ndimage
from scipy.io import wavfile
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support
warnings.filterwarnings('ignore')
root=Path(__file__).resolve().parents[1];tmp=Path(sys.argv[2]);tmp.mkdir(exist_ok=True)
SR=44100;L=11907;C=15;R=1024
names=['OpenHat','ClosedHat','HiHat','Shaker','Clap','Snare','Conga','Bongo','Timbale','Kick','Tom','Crash','Rimshot','Clave','Cowbell']
lab={'OPEN HATS':0,'OPEN HAT':0,'CLOSED HATS':1,'CLOSED HAT':1,'HI HATS':2,'SHAKERS':3,'SHAKER':3,'SHAKERS HOUSE':3,'SHAKERS (NOT HOUSE)':3,'CLAPS':4,'CLAP':4,'SNARES':5,'SNARE':5,'CONGAS':6,'CONGA':6,'BONGOS':7,'TIMBALES':8,'KICK':9,'TOM':10,'CRASH':11,'RIM SHOT':12,'RIMSHOT':12,'CLAVE':13,'COWBELL':14}
pools=[[[] for _ in range(C)] for _ in range(3)];seen=set()
for path in sorted(Path(sys.argv[1]).glob('*.zip')):
 with zipfile.ZipFile(path) as z:
  for name in z.namelist():
   if name.startswith('__MACOSX') or not name.lower().endswith('.wav'):continue
   cat=7 if path.name=='BONGOS SAMPLES DATA 2.zip' else lab.get(name.split('/')[-2].strip().upper(),-1)
   if cat<0:continue
   try:sr,a=wavfile.read(io.BytesIO(z.read(name)))
   except:continue
   key=hashlib.sha256(a.tobytes()+str(sr).encode()).digest()
   if key in seen:continue
   seen.add(key);v=a.astype(np.float32);v=v[:,None] if v.ndim==1 else v
   v=v[:,np.argmax(np.mean(v*v,axis=0))];v/=max(np.max(abs(v)),1e-8)
   g=np.gcd(sr,SR);v=signal.resample_poly(v,SR//g,sr//g).astype(np.float32)
   if len(v)<120:continue
   # Source recording split, exact duplicates excluded before splitting.
   split=0 if key[0]<180 else 1 if key[0]<218 else 2
   if path.name=='BONGOS SAMPLES DATA 2.zip':split=2 # keep independent alternate bank
   dur=len(v)/SR
   if path.name[:3] in ('808','909') or dur<.85:
    starts=[max(0,int(np.argmax(abs(v)>.04))-40)]
   else:
    # linked energy and fast spectral onset cue on actual recordings.
    frame=128;pad=np.pad(v,(0,(-len(v))%frame));e=np.sqrt(np.mean(pad.reshape(-1,frame)**2,axis=1));rise=np.maximum(0,e-np.r_[0,e[:-1]])
    ix,_=signal.find_peaks(rise,prominence=max(.007,np.quantile(rise,.8)*.6),distance=9)
    starts=list(np.maximum(0,ix*frame-90))
    if np.max(abs(v[:500]))>.08:starts=[0]+starts
    if len(starts)>10:starts=np.array(starts)[np.linspace(0,len(starts)-1,10).astype(int)]
   shots=[]
   for st in starts:
    st=int(st);a=np.zeros(L,np.float32);clip=v[st:st+L];a[:len(clip)]=clip
    if np.sqrt(np.mean(a[:2205]**2))>.003:shots.append(a)
   if shots:pools[split][cat].append(shots)
print('recordings',[[len(x) for x in p] for p in pools],flush=True)
rng=np.random.default_rng(905)
starts=[0,353,1058,1940,3263,5027,7673,10319]
bm=np.clip(np.floor(22*np.log(np.maximum(65,np.arange(513)*SR/R)/65)/np.log(20000/65)),0,21).astype(int)
band=np.eye(22)[bm].astype(np.float32);win=np.hanning(R);hz=np.arange(513)*SR/R
def features(w):
 w=w.copy();w/=np.maximum(np.sqrt((w[:,:2205]**2).mean(1,keepdims=True)),1e-6)
 f=np.stack([w[:,s:s+R] for s in starts],axis=1)
 p=np.abs(np.fft.rfft(f*win,axis=-1))**2;tot=p.sum(-1);bt=p@band
 r=np.zeros((len(w),8,25))
 r[:,:,:22]=np.log10(np.maximum(bt/(tot[:,:,None]+1e-10),1e-7))
 r[:,:,22]=np.log10(np.maximum(tot/np.maximum(tot.max(1,keepdims=True),1e-10),1e-7))
 r[:,:,23]=(p@hz)/(tot+1e-10)/20000
 r[:,:,24]=np.log10(np.maximum(np.exp(np.log(p+1e-12).mean(-1))/(p.mean(-1)+1e-12),1e-7))
 e=(w[:,:4928].reshape(-1,28,176)**2).mean(-1)
 return np.concatenate([r.reshape(len(w),200),np.log10(np.maximum(e/(e.max(1,keepdims=True)+1e-12),1e-7))],axis=1).astype(np.float32)
def sample(split,cat):
 p=pools[split][cat];shots=p[rng.integers(len(p))];return shots[rng.integers(len(shots))].copy()
def aug(a,kind):
 if kind==1:a=signal.sosfilt(signal.butter(2,float(rng.uniform(1000,6500)),fs=SR,output='sos'),a)
 if kind==2:a=signal.sosfilt(signal.butter(2,float(rng.uniform(150,2400)),fs=SR,btype='highpass',output='sos'),a)
 if kind==3:a=np.tanh(a*float(rng.uniform(1.5,4)))
 if kind==4:
  for d in (int(.027*SR),int(.056*SR),int(.091*SR)):a[d:]+=a[:-d]*.14
 if kind==5:
  d=int(rng.uniform(.035,.13)*SR);a[d:]+=a[:-d]*.32
 if kind==6:
  pos=np.arange(L)*rng.uniform(.83,1.22);a=np.interp(pos,np.arange(L),a,right=0)
 if kind==7:a=np.sign(a)*np.abs(a)**.75
 return (a/max(np.sqrt(np.mean(a[:2205]**2)),1e-4)).astype(np.float32)
def batch(split,n,save=False):
 cs=[c for c in range(C) if len(pools[split][c])]
 xx=[];yy=[];ww=[]
 for i in range(0,n,128):
  X=np.zeros((min(128,n-i),L),np.float32);Y=np.zeros((len(X),C),np.float32)
  for j in range(len(X)):
   c=int(rng.choice(cs));X[j]=aug(sample(split,c),rng.integers(8));Y[j,c]=1
   if rng.random()<.58 and len(cs)>1:
    for _ in range(1+(rng.random()<.16)):
     c2=int(rng.choice([k for k in cs if k!=c]));off=int(rng.integers(0,500));X[j,off:]+=aug(sample(split,c2),rng.integers(8))[:L-off]*10**(rng.uniform(-13,0)/20);Y[j,c2]=1
   end=int(rng.uniform(.09,.27)*SR) if rng.random()<.3 else L
   X[j,end:]=0;X[j,end-80:end]*=np.linspace(1.,0.,80)
  xx.append(features(X));yy.append(Y)
  if save:ww.append(X)
 return np.concatenate(xx),np.concatenate(yy),np.concatenate(ww) if ww else None
X,Y,_=batch(0,12000);V,VY,VW=batch(1,1300,True);T,TY,TW=batch(2,1800,True)
mean=X.mean(0);sd=np.maximum(X.std(0),.15)
X=(X-mean)/sd;V=(V-mean)/sd;T=(T-mean)/sd
model=MLPClassifier(hidden_layer_sizes=(96,64),activation='relu',solver='adam',alpha=.002,batch_size=192,learning_rate_init=.001,max_iter=22,random_state=91)
model.fit(X,Y)
def metrics(Y,P):
 p,r,f,_=precision_recall_fscore_support(Y,P>=.5,average=None,zero_division=0);return {'macro_f1':float(np.mean(f[Y.sum(0)>0])),'classes':{n:{'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(Y[:,i].sum())} for i,n in enumerate(names)}}
def array(n,x):return 'inline constexpr float '+n+'['+str(x.size)+']={'+','.join(f'{v:.8e}f' for v in x.ravel())+'};\n'
head='#pragma once\nnamespace groove { namespace candidate091 { inline constexpr int D=228,K=96,J=64,C=15;\n'
for n,x in [('mean',mean),('scale',sd),('w1',model.coefs_[0]),('b1',model.intercepts_[0]),('w2',model.coefs_[1]),('b2',model.intercepts_[1]),('w3',model.coefs_[2]),('b3',model.intercepts_[2])]:head+=array(n,x)
(tmp/'candidate.h').write_text(head+'}}\n');np.savez(tmp/'heldout.npz',val=VW,val_y=VY,test=TW,test_y=TY,val_pred=model.predict_proba(V),test_pred=model.predict_proba(T))
m={'validation':metrics(VY,model.predict_proba(V)),'test':metrics(TY,model.predict_proba(T)),'recordings_by_split':[[len(x) for x in p] for p in pools],'notes':'Source-recording hash split, separate bongo bank entirely held out. Weak instrument labels and mixes with known real sources/processing. No independent pack claim for 808/909.'}
(tmp/'candidate_metrics.json').write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2),flush=True)
