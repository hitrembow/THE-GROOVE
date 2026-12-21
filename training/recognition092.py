"""Private recognition research on licensed recordings. No source audio distributed.
Split recordings before augmentation; duplicate labels reconciled; rare unsupported
classes excluded from training/evaluation and left to the previous model.
"""
import os,sys,io,zipfile,hashlib,json,re,warnings,collections
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.io import wavfile
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support
warnings.filterwarnings('ignore')
SR=44100; L=21168; C=15
classes=['OpenHat','ClosedHat','HiHat','Shaker','Clap','Snare','Conga','Bongo','Timbale','Kick','Tom','Crash','Rimshot','Clave','Cowbell']
lab={'OPEN HATS':0,'OPEN HAT':0,'CLOSED HATS':1,'CLOSED HAT':1,'HI HATS':2,'SHAKERS':3,'SHAKER':3,'SHAKERS HOUSE':3,'SHAKERS (NOT HOUSE)':3,'CLAPS':4,'CLAP':4,'SNARES':5,'SNARE':5,'CONGAS':6,'CONGA':6,'BONGOS':7,'TIMBALES':8,'KICK':9,'TOM':10,'CRASH':11,'RIM SHOT':12,'RIMSHOT':12,'CLAVE':13,'COWBELL':14}
S=[0,256,768,1536,2560,4096,6144,8192,11008,13824,16896,19968]; Q=[0,1536,4096]
# Mixed linear and logarithmic frequency bins; extra resolution for membrane resonances.
def bm(n,low,hi):
 f=np.arange(n//2+1)*SR/n
 return np.where(f<low,np.minimum(hi[0]-1,np.floor(f/low*hi[0])),hi[0]+np.clip(np.floor(hi[1]*np.log(np.maximum(f,low)/low)/np.log((SR/2)/low)),0,hi[1]-1)).astype(int)
B1=bm(1024,500,(8,24)); B2=bm(4096,700,(16,24));
A1=np.eye(32,dtype=np.float32)[B1]; A2=np.eye(40,dtype=np.float32)[B2]
D=12*35+3*43+32+12*3

def features(w):
 # w: B, stereo, L. Keep highest-energy channel for spectral profile, and
 # incorporate stereo covariance independently (not a downmix with cancellation).
 z=w[np.arange(len(w)),np.argmax(np.sum(w*w,axis=2),axis=1)]
 def spec(n,starts,A):
  f=np.stack([z[:,s:s+n] for s in starts],axis=1)
  p=abs(fft.rfft(f*np.hanning(n).astype(np.float32),axis=-1))**2
  tot=p.sum(-1); b=p@A; hz=np.arange(n//2+1,dtype=np.float32)*SR/n
  v=np.concatenate([np.log10(np.maximum(b/(tot[:,:,None]+1e-10),1e-7)),np.log10(np.maximum(tot/np.maximum(tot.max(1,keepdims=True),1e-10),1e-7))[:,:,None],((p@hz)/(tot+1e-10)/20000)[:,:,None],np.log10(np.maximum(np.exp(np.log(p+1e-12).mean(-1))/(p.mean(-1)+1e-12),1e-7))[:,:,None]],-1)
  return v.reshape(len(w),-1)
 e=(z[:,:8192].reshape(-1,32,256)**2).mean(-1)
 stereo=np.stack([w[:,:,s:s+1024] for s in S],axis=1); a=(stereo[:,:,0]**2).mean(-1);b=(stereo[:,:,1]**2).mean(-1);c=(stereo[:,:,0]*stereo[:,:,1]).mean(-1)
 st=np.stack([np.log10(np.maximum((a+b-2*c)/(2*(a+b)+1e-10),1e-6)),(a-b)/(a+b+1e-10),c/(np.sqrt(a*b)+1e-10)],axis=-1)
 return np.concatenate([spec(1024,S,A1),spec(4096,Q,A2),np.log10(np.maximum(e/(e.max(1,keepdims=True)+1e-12),1e-7)),st.reshape(len(w),-1)],1).astype(np.float32)

def decode(blob):
 sr,a=wavfile.read(io.BytesIO(blob));a=a.astype(np.float32);a=a[:,None] if a.ndim==1 else a
 if a.shape[1]==1:a=np.repeat(a,2,axis=1)
 a=a[:,:2];a/=max(np.max(abs(a)),1e-9);return sr,a

def catalogue(bank):
 entries={}; ambiguous=0; raw=0; conflicts=0
 for path in sorted(Path(bank).glob('*.zip')):
  with zipfile.ZipFile(path) as z:
   for name in z.namelist():
    if not name.lower().endswith('.wav') or name.startswith('__MACOSX'):continue
    cat=7 if path.name=='BONGOS SAMPLES DATA 2.zip' else lab.get(name.split('/')[-2].strip().upper(),-1)
    if cat<0:continue
    raw+=1
    try: sr,a=decode(z.read(name))
    except Exception:continue
    key=hashlib.sha256(np.round(a*32767).astype('<i2').tobytes()+str(sr).encode()).hexdigest()
    if key not in entries:entries[key]={'refs':[],'sr':sr,'length':len(a)}
    entries[key]['refs'].append((str(path),name,cat))
 rows=[]
 for key,v in entries.items():
  kinds=set(t[2] for t in v['refs']); name=v['refs'][0][1].split('/')[-1].lower()
  if 2 in kinds and (0 in kinds or 1 in kinds):kinds.remove(2);conflicts+=1
  if len(kinds)!=1:ambiguous+=1;continue
  k=next(iter(kinds));path,n,_=v['refs'][0]
  # Explicitly named subtype is stronger evidence than generic folder.
  if k==2:
   if re.search(r'(open[_ -]?(?:hi[_ -]?)?hat|hat[_ -]?open)',name):k=0
   elif re.search(r'(closed[_ -]?(?:hi[_ -]?)?hat|hat[_ -]?closed)',name):k=1
  # Drum fills / clearly named mixed tracks aren't clean supervised sources.
  if ('fill' in name and ('snare' not in name or 'drum_fill' in name)):continue
  pack=Path(path).name
  if pack.startswith(('808','909')): group=pack[:3]+'_'+str(k)+'_'+re.sub(r'_[0-9]+(?=\.wav$)','',name)
  elif pack.startswith('BONGOS AND'):group='HL_'+str(k)+'_'+name.split('_')[-2]
  elif pack.startswith('BONGOS SAMPLES'):group='ALT_'+str(k)+'_'+re.sub(r' (?:t?\d+)\.wav$','',name)
  else:group='_'.join(name.split('_')[:2])+'_'+str(k)
  rows.append(dict(key=key,path=path,name=n,cat=k,group=group,seconds=v['length']/v['sr']))
 print('catalogue',raw,len(rows),'conflicting generic hats corrected',conflicts,'ambiguous excluded',ambiguous,flush=True)
 return rows,dict(raw=raw,unique_labelled=len(rows),duplicate_or_conflict=raw-len(rows),generic_duplicates_corrected=conflicts,ambiguous_excluded=ambiguous)

def split_rows(rows):
 # Keep clearly related commercial pack names together where enough groups exist.
 # Machine variants within same device: reserve source recordings, because only
 # two devices supplied; no claim of cross-device generalization.
 rng=np.random.default_rng(9217)
 groups=collections.defaultdict(list)
 for r in rows:groups[r['cat']].append(r)
 counts=np.zeros((3,C),int)
 for k,rr in groups.items():
  by=collections.defaultdict(list)
  for r in rr:by[r['group']].append(r)
  if len(rr)<5:
   for r in rr:r['split']=0;counts[0,k]+=1
   continue
  # For one overwhelmingly large pack, partition by exact recording, keeping
  # near duplicates normalized/deduplicated; disjoint recordings, not packs.
  gg=[]
  for g,rs in by.items():
   if len(rs)>max(4,.25*len(rr)):
    gg.extend([[r] for r in rs])
   else:gg.append(rs)
  rng.shuffle(gg); gg.sort(key=len)
  targets=np.array([.70,.15,.15])*len(rr); actual=np.zeros(3)
  for j,rs in enumerate(gg[::-1]):
   # Seed validation and test with smaller groups at the end if needed.
   s=int(np.argmax(targets-actual))
   if j>=len(gg)-2:
    missing=[i for i in [1,2] if actual[i]==0]
    if missing:s=missing[0]
   for r in rs:r['split']=s;counts[s,k]+=1
   actual[s]+=len(rs)
 print('recordings by split',counts.tolist(),flush=True)
 return counts

def load_pools(rows):
 pools=[[[] for _ in range(C)] for _ in range(3)]; zs={}; rejected=0
 for i,r in enumerate(rows):
  path=r['path'];zs.setdefault(path,zipfile.ZipFile(path)) if path not in zs else None
  sr,a=decode(zs[path].read(r['name']));d=np.gcd(sr,SR);a=signal.resample_poly(a,SR//d,sr//d,axis=0).astype(np.float32)
  x=a[:,np.argmax(np.sum(a*a,axis=0))];peak=np.max(abs(x));
  if peak<1e-7:rejected+=1;continue
  # Smooth energy plus multi-band positive spectral flux. Candidate boundaries
  # are refined to local rise rather than a fixed grid.
  if Path(path).name.startswith(('808','909')) or len(x)<.85*SR:
   e=np.sqrt(np.convolve(x*x,np.ones(64,np.float32)/64,'same'));p=np.where(e>e.max()*.045)[0];points=[max(0,int(p[0])-40)] if len(p) else [0]
  else:
   hop=128;n=512;pad=np.pad(x,(n//2,n//2));frames=np.lib.stride_tricks.sliding_window_view(pad,n)[::hop];p=abs(fft.rfft(frames*np.hanning(n).astype(np.float32),axis=1));p=np.log1p(p*6);flux=np.maximum(0,p[1:]-p[:-1]).mean(1);env=np.sqrt((frames**2).mean(1));rise=np.maximum(0,np.diff(env));flux=flux/(np.quantile(flux,.95)+1e-8)+.6*rise/(np.quantile(rise,.95)+1e-8)
   pp,_=signal.find_peaks(flux,prominence=max(.07,np.quantile(flux,.60)*.40),distance=7)
   pp=pp[np.argsort(flux[pp])[-28:]];points=sorted(set([max(0,int(t*hop)-120) for t in pp]+([0] if np.max(abs(x[:512]))>peak*.1 else [])))
  shots=[]
  for j,st in enumerate(points):
   # use real isolated attack until next observed onset; include uncropped tail
   # for isolated one shots; allow tail truncation during augmentation.
   en=min(len(a),st+L,points[j+1] if j+1<len(points) else len(a))
   if en-st<240:continue
   w=np.zeros((2,L),np.float32);w[:,:en-st]=a[st:en].T
   nrm=np.sqrt(np.mean(w[:,:2205]**2));
   if nrm<.004:continue
   tail=min(80,en-st);w[:,en-st-tail:en-st]*=np.linspace(1.,0.,tail,dtype=np.float32);w/=nrm;shots.append(w)
  if shots:pools[r['split']][r['cat']].append(shots)
  else:rejected+=1
  if i%100==0:print('prepared',i,len(rows),flush=True)
 for z in zs.values():z.close()
 print('pools',[[len(x) for x in p] for p in pools],'rejected',rejected,flush=True)
 return pools

def datasets(pools,out):
 rng=np.random.default_rng(9229); avail=[k for k in range(C) if all(len(pools[s][k]) for s in range(3))]
 print('trained classes',avail,flush=True)
 def sample(s,k):
  p=pools[s][k];a=p[rng.integers(len(p))];return a[rng.integers(len(a))].copy()
 def augment(a,kind):
  if kind==1:a=signal.sosfilt(signal.butter(2,float(rng.uniform(1000,13000)),fs=SR,output='sos'),a,axis=-1)
  if kind==2:a=signal.sosfilt(signal.butter(2,float(rng.uniform(90,1800)),fs=SR,btype='highpass',output='sos'),a,axis=-1)
  if kind==3:a=np.tanh(a*float(rng.uniform(.8,3)))
  if kind==4:
   for delay in (.021,.047,.093,.173):
    d=int(delay*SR);a[:,d:]+=a[:,:-d]*float(rng.uniform(.07,.22))
  if kind==5:
   d=int(rng.uniform(.045,.15)*SR);a[:,d:]+=a[:,:-d]*float(rng.uniform(.15,.55))
  if kind==6:
   pos=np.arange(L)*rng.uniform(.80,1.25);a=np.stack([np.interp(pos,np.arange(L),c,right=0) for c in a])
  if kind==7:a=np.sign(a)*abs(a)**float(rng.uniform(.55,.9))
  if rng.random()<.30:
   pan=rng.uniform(.45,1.);a[rng.integers(2)]*=pan
  if rng.random()<.15:a[:]=a.mean(0)
  return (a/max(np.sqrt(np.mean(a[:,:2205]**2)),1e-4)).astype(np.float32)
 def batch(s,n,mix,save):
  xx=[];yy=[];ww=[];md=[]
  for start in range(0,n,128):
   N=min(128,n-start);X=np.zeros((N,2,L),np.float32);Y=np.zeros((N,C),np.float32);M=np.zeros(N,np.int8)
   for j in range(N):
    k=int(rng.choice(avail));X[j]=augment(sample(s,k),rng.integers(9));Y[j,k]=1
    if rng.random()<mix:
     for _ in range(1+int(rng.random()<.20)):
      k2=int(rng.choice([q for q in avail if q!=k and not Y[j,q]]));off=int(rng.integers(0,600));X[j,:,off:]+=augment(sample(s,k2),rng.integers(9))[:,:L-off]*10**(rng.uniform(-13,2)/20);Y[j,k2]=1;M[j]=1
    if rng.random()<.35:
     end=int(rng.uniform(.065,.30)*SR);X[j,:,end:]=0;X[j,:,end-80:end]*=np.linspace(1.,0.,80)
    X[j]/=max(np.sqrt(np.mean(X[j,:,:2205]**2)),1e-5)
   xx.append(features(X));yy.append(Y);md.append(M)
   if save:ww.append(X)
   if start%4096==0:print('features',s,start,n,flush=True)
  return np.concatenate(xx),np.concatenate(yy),np.concatenate(md),np.concatenate(ww) if ww else None
 X,Y,M,_=batch(0,42000,.62,False); V,VY,VM,VW=batch(1,2400,.62,True);T,TY,TM,TW=batch(2,3000,.62,True)
 np.savez(out/'features.npz',X=X,Y=Y,V=V,VY=VY,T=T,TY=TY,VM=VM,TM=TM,active=np.array(avail))
 np.savez(out/'holdout.npz',val=VW,val_y=VY,test=TW,test_y=TY,VM=VM,TM=TM)
 return X,Y,V,VY,T,TY,VM,TM,avail

def train(out):
 f=np.load(out/'features.npz');X,Y,V,VY,T,TY,VM,TM,avail=[f[k] for k in ['X','Y','V','VY','T','TY','VM','TM','active']]
 mean=X.mean(0);sd=np.maximum(X.std(0),.12);X=(X-mean)/sd;V=(V-mean)/sd;T=(T-mean)/sd
 def score(y,p,threshold=.5):
  pr,re,fs,su=precision_recall_fscore_support(y,p>=threshold,average=None,zero_division=0);return {'macro_f1':float(np.mean(fs[avail])),'f1':fs.tolist(),'precision':pr.tolist(),'recall':re.tolist(),'support':su.tolist()}
 best=None
 # Validation-only early stopping and per-class calibration; don't choose on test.
 model=MLPClassifier(hidden_layer_sizes=(192,96),activation='relu',solver='adam',alpha=.001,batch_size=256,learning_rate_init=.001,random_state=92,max_iter=1,warm_start=True,shuffle=True)
 import copy
 for epoch in range(40):
  model.fit(X,Y)
  if epoch%2==1:
   p=model.predict_proba(V);th=np.full(C,.5)
   for k in avail:
    scores=[]
    for t in np.arange(.20,.81,.025):
     tp=np.sum((p[:,k]>=t)&(VY[:,k]>0));fp=np.sum((p[:,k]>=t)&(VY[:,k]==0));fn=np.sum((p[:,k]<t)&(VY[:,k]>0));scores.append((2*tp/(2*tp+fp+fn+1e-9),t))
    th[k]=max(scores)[1]
   a=score(VY,p,th);print('epoch',epoch+1,round(a['macro_f1'],4),np.round(np.array(a['f1'])[avail],3),flush=True)
   if best is None or a['macro_f1']>best[0]:best=(a['macro_f1'],copy.deepcopy(model),th.copy(),epoch+1)
   elif epoch-best[3]>10:break
 _,m,th,epoch=best
 Vp=m.predict_proba(V);Tp=m.predict_proba(T);val=score(VY,Vp,th);test=score(TY,Tp,th)
 np.savez(out/'model.npz',mean=mean,scale=sd,w1=m.coefs_[0],w2=m.coefs_[1],w3=m.coefs_[2],b1=m.intercepts_[0],b2=m.intercepts_[1],b3=m.intercepts_[2],threshold=th,active=avail,val_probs=Vp,test_probs=Tp)
 metrics={'classes':classes,'val':val,'test':test,'test_single':score(TY[TM==0],Tp[TM==0],th),'test_overlap':score(TY[TM==1],Tp[TM==1],th),'epoch':epoch,'threshold':th.tolist(),'active':avail.tolist(),'notes':'Source-recording-held-out, normalized duplicates removed, related pack groups reserved where feasible; limited rare source recordings unvalidated. Loop labels weak, mixtures of real sources. No fabricated drum audio.'}
 (out/'model_metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':
 out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
 if not (out/'features.npz').exists():
  rows,audit=catalogue(sys.argv[1]);counts=split_rows(rows);audit['counts']=counts.tolist();(out/'audit.json').write_text(json.dumps(audit,indent=2));pools=load_pools(rows);datasets(pools,out)
 train(out)
