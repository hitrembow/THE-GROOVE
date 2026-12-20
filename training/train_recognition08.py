"""Hierarchical recognition trained and tested with only authorized WAV sources."""
import warnings,json,os
from pathlib import Path
import numpy as np
from scipy import signal
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score,precision_recall_fscore_support,confusion_matrix
from train_real import ROOT,SR,L,D,features,augment
from prepare_real08 import NAMES,C
warnings.filterwarnings('ignore',category=UserWarning)
OUT=ROOT/'training'/'real08_private'
BASE=os.environ.get('GROOVE08_BASELINE')=='1'
data=np.load(OUT/'index.npz');waves=np.load(OUT/'waves.npy',mmap_mode='r')
labels=data['labels'];splits=data['splits'];files=data['files'];groups=data['groups']
FAMILIES=['Hat']+NAMES[3:]
F=len(FAMILIES)
def fam(c):return max(0,c-2)
pools={}
for s in range(3):
 for c in range(C):
  ids=np.unique(files[(splits==s)&(labels==c)])
  # Balance sources at pack level, then recording, then event.
  pools[s,c]=[[np.flatnonzero(files==i) for i in ids[groups[ids]==g]] for g in np.unique(groups[ids])]
def pick(s,c,r):
 pp=pools[s,c];group=pp[r.integers(len(pp))];ids=group[r.integers(len(group))];return np.array(waves[ids[r.integers(len(ids))],:L])
def batch_examples(s,n,seed,sub=False,mix=.30):
 r=np.random.default_rng(seed);X=[];Y=[]
 cs=[c for c in (range(2) if sub else range(C)) if len(pools[s,c])]
 fs=np.unique([fam(c) for c in cs])
 for start in range(0,n,96):
  m=min(96,n-start);wave=np.zeros((m,L),np.float32);y=np.zeros((m,1 if sub else F),np.float32)
  for i in range(m):
   if sub:c=int(r.choice(cs))
   else:
    fc=int(r.choice(fs));c=int(r.choice([c for c in cs if fam(c)==fc]))
   a=augment(pick(s,c,r),r)
   # Extra real drum-machine processing challenge: filter and drive actual
   # kick, tom and skin-percussion recordings. Do not equate low-end with kick.
   if not BASE and c in (9,10,6,7) and r.random()<.48:
    edge=float(r.uniform(65,280) if r.random()<.70 else r.uniform(240,650))
    typ='highpass' if r.random()<.60 else 'lowpass'
    a=signal.sosfilt(signal.butter(int(r.integers(1,4)),edge,fs=SR,btype=typ,output='sos'),a).astype(np.float32)
    if r.random()<.45:
     peak=max(1e-8,np.max(np.abs(a)));a=np.tanh(a*r.uniform(1.3,3.8)/peak)*peak
    a/=max(1e-6,np.sqrt(np.mean(a[:2205]**2)))
   wave[i]=a;y[i,0 if sub else fam(c)]=float(c==1) if sub else 1
   # Random real tails obscured by other events, like tight percussion loops.
   if r.random()<(.30 if BASE or not sub else .12):
    end=int(r.uniform(.055 if BASE or not sub else .125,.245)*SR);wave[i,end:]=0;wave[i,end-80:end]*=np.linspace(1,0,80)
   other=[k for k in range(C) if len(pools[s,k]) and fam(k)!=fam(c)]
   if len(other) and r.random()<mix:
    c2=int(r.choice(other));b=augment(pick(s,c2,r),r);gain=10**(r.uniform(-13,-3 if sub else 0)/20)
    off=int(r.integers(0,1250));wave[i,off:]+=gain*b[:L-off]
    if not sub:y[i,fam(c2)]=1
  X.append(features(wave));Y.append(y)
 return np.concatenate(X),np.concatenate(Y)
def train(sub,n,seed):
 X,Y=batch_examples(0,n,seed,sub);V,VY=batch_examples(1,4000,seed+1,sub);T,TY=batch_examples(2,5500,seed+2,sub)
 mean=X.mean(0);sd=np.maximum(X.std(0),.15);X=(X-mean)/sd;V=(V-mean)/sd;T=(T-mean)/sd
 if sub:Y=Y.ravel();VY=VY.ravel();TY=TY.ravel()
 clf=MLPClassifier(hidden_layer_sizes=(128,80) if not sub else (64,40),activation='relu',solver='adam',alpha=.0018,batch_size=192,learning_rate_init=.001,random_state=seed,warm_start=True,max_iter=1)
 best=-1;params=None
 def prob(xx):
  p=clf.predict_proba(xx);return p[:,1] if sub else p
 supported=np.flatnonzero(VY.sum(0)>0) if not sub else None
 for e in range(25):
  clf.fit(X,Y);p=prob(V)
  score=f1_score(VY,p>=.5,average='macro',zero_division=0) if sub else f1_score(VY[:,supported],p[:,supported]>=.5,average='macro',zero_division=0)
  if score>best:best=score;params=([w.copy() for w in clf.coefs_],[v.copy() for v in clf.intercepts_],e)
  if e%5==0:print('subtype' if sub else 'family','epoch',e+1,'validation',round(score,4),flush=True)
 clf.coefs_,clf.intercepts_,epoch=params
 vp,tp=prob(V),prob(T)
 if sub:
  threshold=np.array([.5])
  metrics={'augmented_macro_f1':float(f1_score(TY,tp>=.5,average='macro',zero_division=0)),'augmented_accuracy':float(np.mean((tp>=.5)==TY))}
 else:
  th=[]
  for j in range(F):
   if VY[:,j].sum()==0:th.append(.90);continue
   opts=np.arange(.5,.91,.025);scores=[f1_score(VY[:,j],vp[:,j]>=t,zero_division=0) for t in opts];th.append(float(opts[np.argmax(scores)]))
  threshold=np.array(th)
  pr,rec,fs,_=precision_recall_fscore_support(TY,tp>=threshold,average=None,zero_division=0)
  metrics={'by_family':{c:{'precision':float(pr[i]),'recall':float(rec[i]),'f1':float(fs[i]),'threshold':th[i],'augmented_support':int(TY[:,i].sum())} for i,c in enumerate(FAMILIES)},'augmented_supported_macro_f1':float(fs[TY.sum(0)>0].mean())}
 # Pure held-out event estimates on source WAV-derived windows.
 ids=np.flatnonzero((splits==2)&((labels<2) if sub else True))
 xx=np.concatenate([features(np.array(waves[j,:L])) for j in np.array_split(ids,max(1,len(ids)//96))]);p=prob((xx-mean)/sd)
 truth=labels[ids] if sub else np.array([fam(c) for c in labels[ids]])
 rpred=(p>=.5).astype(int) if sub else p.argmax(1)
 accept=((p>=.80)|(p<=.20)) if sub else p.max(1)>=threshold[rpred]
 conf=confusion_matrix(truth,rpred,labels=np.arange(2 if sub else F))
 metrics.update({'real_event_count':len(ids),'real_event_top1':float(np.mean(rpred==truth)),'coverage':float(np.mean(accept)),'accepted_accuracy':float(np.mean(rpred[accept]==truth[accept])) if any(accept) else None,'confusion_real_event':conf.tolist()})
 names=['OpenHat','ClosedHat'] if sub else FAMILIES
 metrics['real_event_by_class']={name:{'support':int((truth==i).sum()),'top1_recall':float(np.mean(rpred[truth==i]==i)) if any(truth==i) else None,'precision':float(np.mean(truth[rpred==i]==i)) if any(rpred==i) else None} for i,name in enumerate(names)}
 fscores=[];classfile={}
 for fid in np.unique(files[ids]):
  j=files[ids]==fid;v=p[j].mean(0);pred=int(v>=.5) if sub else int(v.argmax());tr=int(truth[j][0]);fscores.append(pred==tr);classfile.setdefault(names[tr],[]).append(pred==tr)
 metrics['real_file_count']=len(fscores);metrics['real_file_top1']=float(np.mean(fscores));metrics['real_file_by_class']={k:{'support':len(v),'accuracy':float(np.mean(v))} for k,v in classfile.items()}
 return clf,mean,sd,threshold,metrics
def arr(name,a):
 f=np.asarray(a).ravel()
 def val(v):
  q=format(float(v),'.8g');return q+('f' if '.' in q or 'e' in q else '.0f')
 return f'inline constexpr float {name}[{len(f)}]={{\n'+',\n'.join(','.join(val(v) for v in f[i:i+12]) for i in range(0,len(f),12))+'\n};\n'
def export_head(x,name,head):
 clf,mean,sd,threshold,m=head;k,j=clf.hidden_layer_sizes;c=clf.coefs_[-1].shape[-1]
 x+=f'namespace {name} {{ inline constexpr int D={D},K={k},J={j},C={c};\n'
 for n,a in [('mean',mean),('scale',sd),('w1',clf.coefs_[0]),('b1',clf.intercepts_[0]),('w2',clf.coefs_[1]),('b2',clf.intercepts_[1]),('w3',clf.coefs_[2]),('b3',clf.intercepts_[2]),('threshold',threshold)]:x+=arr(n,a)
 return x+'}\n'
family_n,sub_n=(36000,15000) if BASE else (42000,18000)
family=train(False,family_n,1800);sub=train(True,sub_n,1900)
out='// 0.8 real recording hierarchical recognition, no raw audio.\n#pragma once\nnamespace groove { namespace real08 {\n'
out=export_head(out,'family',family);out=export_head(out,'subtype',sub);out+='}}\n'
(OUT/('drum_base.h' if BASE else 'drum_specialist.h')).write_text(out)
metrics={'family':family[-1],'hat_subtype':sub[-1],'train_variants_family':family_n,'train_variants_subtype':sub_n,'notes':'Older acoustic source groups disjoint; the second bongo bank is pattern-code split across BPMs. Machine sources partitioned by recording/correlation cluster within a shared commercial collection; rare categories without heldout sources remain unvalidated. Real-event labels from folder metadata, not manual event annotations. No commercial full-mix guarantee.'}
(OUT/('recognition_metrics_base.json' if BASE else 'recognition_metrics_specialist.json')).write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
