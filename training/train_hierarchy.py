"""Hierarchical recognition and spectral mask training using real authorized WAV-derived events.
Run train_real.py with GROOVE_EXTRACT_ONLY=1 first. The bank stays private.
"""
from pathlib import Path
import numpy as np, json, warnings, os
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score,precision_recall_fscore_support,confusion_matrix
from train_real import ROOT,OUT,SR,L,NAMES,C,D,features,augment
warnings.filterwarnings('ignore',category=UserWarning)
data=np.load(OUT/'bank.npz');waves=data['waves']; labs=data['labels'];splits=data['splits'];files=data['files'];names=data['names']
rng=np.random.default_rng(535)
FAMILIES=['Hat','Shaker','Clap','Snare','Conga','Bongo','Timbale']
# class IDs from source bank (specific hat labels intentionally share family)
def fam(c):return 0 if c<=2 else c-2
pools={}
for s in range(3):
 for c in range(C):
  ids=np.unique(files[(splits==s)&(labs==c)])
  pools[s,c]=[np.where(files==i)[0] for i in ids]
def pick(s,c,r):
 groups=pools[s,c]; ids=groups[r.integers(len(groups))];return waves[ids[r.integers(len(ids))]]
def variants(s,num,seed,sub=False,aug=True,mix=.30):
 r=np.random.default_rng(seed);X=[];Y=[]
 for start in range(0,num,96):
  m=min(96,num-start);wave=np.zeros((m,L),np.float32);y=np.zeros((m,1 if sub else 7),np.float32)
  for i in range(m):
   if sub:c=int(r.integers(2))
   else:
    fc=int(r.integers(7));c=int(r.integers(3)) if fc==0 else fc+2
   a=pick(s,c,r);wave[i]=augment(a,r) if aug else a
   y[i,0 if sub else fam(c)]=float(c==1) if sub else 1.
   if r.random()<mix:
    c2=int(r.choice([j for j in range(3,C)] if sub else [j for j in range(C) if fam(j)!=fam(c)]))
    b=pick(s,c2,r);g=10**(r.uniform(-13,-3 if sub else 0)/20)
    b=augment(b,r) if aug else b
    off=int(r.integers(0,512));wave[i,off:]+=g*b[:L-off]
    if not sub:y[i,fam(c2)]=1
  X.append(features(wave));Y.append(y)
 return np.concatenate(X),np.concatenate(Y)
def train_head(sub,num,seed):
 X,Y=variants(0,num,seed,sub,True,.30);V,VY=variants(1,2800,seed+1,sub,True,.30);T,TY=variants(2,3400,seed+2,sub,True,.30)
 mean=X.mean(0);sd=np.maximum(X.std(0),.15)
 X=(X-mean)/sd;V=(V-mean)/sd;T=(T-mean)/sd
 if sub:Y=Y.ravel();VY=VY.ravel();TY=TY.ravel()
 clf=MLPClassifier(hidden_layer_sizes=(96,64) if not sub else (48,32),activation='relu',solver='adam',alpha=.0012,batch_size=128,learning_rate_init=.001,random_state=seed,warm_start=True,max_iter=1)
 best=-1;params=None
 def prob(xx):
  p=clf.predict_proba(xx)
  return p[:,1] if sub else p
 for e in range(24):
  clf.fit(X,Y);p=prob(V)
  score=f1_score(VY,p>=.5,average='macro',zero_division=0)
  if score>best:best=score;params=([w.copy() for w in clf.coefs_],[b.copy() for b in clf.intercepts_],e)
  if e%6==0:print('subtype' if sub else 'family','epoch',e+1,'validation',round(score,4),flush=True)
 clf.coefs_,clf.intercepts_,epoch=params
 vp=prob(V);tp=prob(T)
 if sub:
  threshold=.5
  vf=f1_score(TY,tp>=threshold,average='macro',zero_division=0)
  accepted=(tp>=.73)|(tp<=.27)
  metrics={'augmented_macro_f1':float(vf),'augmented_accuracy':float(np.mean((tp>=.5)==TY)),'augmented_coverage_at_73':float(np.mean(accepted)),'augmented_accuracy_accepted':float(np.mean((tp[accepted]>=.5)==TY[accepted])) if any(accepted) else 0}
 else:
  threshold=[]
  for j in range(7):
   options=np.arange(.50,.86,.025);scores=[f1_score(VY[:,j],vp[:,j]>=t,zero_division=0) for t in options]
   threshold.append(float(options[np.argmax(scores)]))
  pr,rec,fs,_=precision_recall_fscore_support(TY,tp>=threshold,average=None,zero_division=0)
  metrics={'augmented_macro_f1':float(fs.mean()),'by_family':{n:{'precision':float(pr[i]),'recall':float(rec[i]),'f1':float(fs[i]),'threshold':threshold[i]} for i,n in enumerate(FAMILIES)}}
 # Evaluate unaugmented, held-out source files at event and file level.
 ids=np.where((splits==2)&((labs<2) if sub else True))[0]
 # compute feature chunks in batches to keep memory low
 xx=np.concatenate([features(waves[i:i+1]) for i in ids]);p=prob((xx-mean)/sd)
 truth=labs[ids] if sub else np.array([fam(c) for c in labs[ids]])
 if sub:
  rpred=(p>=.5).astype(int);accept=(p>=.73)|(p<=.27)
 else:
  rpred=p.argmax(1);accept=p.max(1)>=np.array(threshold)[rpred]
 metrics['real_event_count']=len(ids);metrics['real_event_top1']=float(np.mean(rpred==truth));metrics['real_event_coverage']=float(np.mean(accept));metrics['real_event_accepted_accuracy']=float(np.mean(rpred[accept]==truth[accept])) if any(accept) else 0
 file_scores=[]
 for fid in np.unique(files[ids]):
  j=files[ids]==fid; v=p[j].mean(0);pred=int(v>=.5) if sub else int(v.argmax()); file_scores.append(pred==truth[j][0])
 metrics['real_file_count']=len(file_scores);metrics['real_file_top1']=float(np.mean(file_scores))
 metrics['confusion_real_event']=confusion_matrix(truth,rpred,labels=np.arange(2 if sub else 7)).tolist()
 return clf,mean,sd,np.array(threshold),metrics
def arr(name,a):
 f=np.asarray(a).ravel()
 return f'inline constexpr float {name}[{len(f)}]={{\n'+',\n'.join(','.join(format(float(v),'.8g')+('f' if '.' in format(float(v),'.8g') or 'e' in format(float(v),'.8g') else '.0f') for v in f[i:i+12]) for i in range(0,len(f),12))+'\n};\n'
def export_head(out,name,head):
 clf,mean,sd,threshold,m=head; k,j=clf.hidden_layer_sizes;c=clf.coefs_[-1].shape[-1]
 out+=f'namespace {name} {{ inline constexpr int D={D},K={k},J={j},C={c};\n'
 for n,a in [('mean',mean),('scale',sd),('w1',clf.coefs_[0]),('b1',clf.intercepts_[0]),('w2',clf.coefs_[1]),('b2',clf.intercepts_[1]),('w3',clf.coefs_[2]),('b3',clf.intercepts_[2]),('threshold',threshold)]:out+=arr(n,a)
 return out+'}\n'
family=train_head(False,20000,1300)
sub=train_head(True,10000,1500)
out='// Hierarchical real percussion recognition. No audio or generated source tones.\n#pragma once\nnamespace groove { namespace real_model {\n'
out=export_head(out,'family',family);out=export_head(out,'subtype',sub);out+='}}\n'
(ROOT/'src'/'RealDrumModel.h').write_text(out)
metrics={'family':family[-1],'hat_subtype':sub[-1],'notes':'Source packs are disjoint by inferred prefix and exact WAV deduplication. Reused the initial holdout to compare redesigned models; this is exploratory, not a fully independent final test. Labels are weak folder-level labels. No claim for commercial full-mix accuracy.'}
(OUT/'hierarchy_metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
