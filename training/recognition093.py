"""Experimental 0.9.3 recognition candidate. Authorized real recordings only.
Train / epoch-validation / calibration / test groups are disjoint by source group.
The entire new Tech House pack stays unused; it requires genuine hit annotation.
No audio, derived audio, sample filenames or per-file feature vectors exported.
"""
import os,sys,io,zipfile,hashlib,json,re,warnings,collections,struct,subprocess
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.io import wavfile
from sklearn.metrics import precision_recall_fscore_support,roc_auc_score
import recognition092 as old
warnings.filterwarnings('ignore')
SR=44100; L=21168; C=17
NAMES=old.classes+['Tambourine','HandDrumFamily']
PRIOR=[0,1,2,3,4,5,6,7,9]
AUG_NAMES=['dry','lowpass','highpass','saturation','reverb','delay','pitch','transient','width']
S512=[0,128,256,512,1024,2048]
S256=[0,64,128,256]
def feat(w):
 z=w[np.arange(len(w)),np.argmax(np.sum(w*w,axis=2),axis=1)]
 def short(n,st):
  A=np.eye(16,dtype=np.float32)[old.bm(n,1000,(4,12))]
  f=np.stack([z[:,s:s+n] for s in st],axis=1)
  p=abs(fft.rfft(f*np.hanning(n).astype(np.float32),axis=-1))**2
  total=p.sum(-1); b=p@A; hz=np.arange(n//2+1,dtype=np.float32)*SR/n
  return np.concatenate([np.log10(np.maximum(b/(total[:,:,None]+1e-10),1e-7)),np.log10(np.maximum(total/np.maximum(total.max(1,keepdims=True),1e-10),1e-7))[:,:,None],((p@hz)/(total+1e-10)/20000)[:,:,None],np.log10(np.maximum(np.exp(np.log(p+1e-12).mean(-1))/(p.mean(-1)+1e-12),1e-7))[:,:,None]],-1).reshape(len(w),-1)
 return np.concatenate([old.features(w),short(512,S512),short(256,S256)],1).astype(np.float32)
D=807
def load_manifest(base,out):
 rows,_=old.catalogue(base/'recovered'); audit=json.loads(Path(os.environ.get('GROOVE093_MANIFEST','/mnt/data/The_Groove_0.9.3_Auditoria_Nuevos_Bancos.json')).read_text())
 for r in rows:
  r['path']=str(Path(r['path']).resolve());r['pack']=Path(r['path']).name
  r['group']=r['pack']+':'+r['group']
  # Device banks have only two devices. Keep variant families in one group;
  # otherwise entire device may be held out for classes with enough other packs.
  if r['pack'].startswith(('808','909')):
   name=Path(r['name']).stem
   r['group']=r['pack']+':'+str(r['cat'])+':'+re.sub(r'([_ -]?\d+)$','',name).lower()
  r['new']=False;r['kind']='weak_loop_or_shot'
 for a in audit['inventory']:
  role=a['proposed_role']; label=a['category_hint']; cat={'Shaker':3,'Tambourine':15,'Hat family':2,'Snare family':5}.get(label)
  if cat is None or role not in ('confuser_training_candidate','weak_family_training_candidate'):continue
  rows.append(dict(key=a['pcm_gain_normalized_sha256'],cat=cat,path=str(base/'upload'/a['bank']),name=a['member'],seconds=a['seconds'],group=a['bank']+':'+label,pack=a['bank'],new=True,kind=a['format_hint']))
 # Fixed stratified groups, no new-bank files used for held-out score.
 rng=np.random.default_rng(9361); splits=collections.Counter()
 for k in range(C-1):
  rr=[r for r in rows if r['cat']==k]
  for r in rr:r['split']=0
  by=collections.defaultdict(list)
  for r in rr:
   if not r['new']:by[r['group']].append(r)
  groups=list(by.values());rng.shuffle(groups);groups.sort(key=len)
  n=len(groups);total=sum(map(len,groups))
  # A class with <4 independent groups is not scored as validated. Keep
  # all scarce groups for train, use baseline fallback at runtime.
  if n>=4:
   goals=[max(1,round(total*.12)),max(1,round(total*.12)),max(1,round(total*.15))]
   chosen=[]
   for split,goal in zip([3,1,2],goals):
    take=[];cnt=0
    # Prefer different source packs for val/cal/test when possible.
    while len(groups)>1 and cnt<goal:
     candidates=[(abs(len(g)-(goal-cnt))+ (2 if g[0]['pack'] in chosen else 0),i) for i,g in enumerate(groups)]
     _,idx=min(candidates);g=groups.pop(idx);take.extend(g);cnt+=len(g);chosen.append(g[0]['pack'])
     if len(groups)<(4-split if split in (1,2) else 3):break
    for r in take:r['split']=split
  for r in rr:splits[r['split'],k]+=1
 print('recordings by group disjoint splits',[[splits[s,k] for k in range(C)] for s in range(4)],flush=True)
 # Keep source-recording hashes private in intermediate only.
 json.dump(rows,open(out/'private_split.json','w'))
 return rows,audit
def read(z,n):
 sr,a=old.decode(z.read(n)); gg=np.gcd(sr,SR)
 if sr!=SR:a=signal.resample_poly(a,SR//gg,sr//gg,axis=0).astype(np.float32)
 return a.T.copy()
def stream_detect(cli,a):
 cli.stdin.write(struct.pack('<I',a.shape[1]));cli.stdin.write(np.ascontiguousarray(a,dtype='<f4').tobytes());cli.stdin.flush()
 b=cli.stdout.read(4)
 if len(b)!=4:raise RuntimeError('detector closed')
 n=struct.unpack('<I',b)[0]
 return np.frombuffer(cli.stdout.read(4*n),dtype='<u4').astype(int)
def normal(w):
 return (w/max(float(np.sqrt(np.mean(w[:,:2205]**2))),1e-5)).astype(np.float32)
def cut(a,st,end):
 w=np.zeros((2,L),np.float32);n=min(L,end-st,a.shape[1]-st)
 if n<64:return None
 w[:,:n]=a[:,st:st+n]
 if n<L:w[:,n-min(80,n):n]*=np.linspace(1,0,min(80,n),dtype=np.float32)
 if np.sqrt(np.mean(w[:,:2205]**2))<.003:return None
 return normal(w)
def build_pools(rows,audit,cli_path,base,out):
 rng=np.random.default_rng(9364); pools=[[[] for k in range(C)] for s in range(4)]; zs={}; counts=collections.Counter()
 # Buffered writes to pipe ensure each PCM block is sent in full.
 cli=subprocess.Popen([str(cli_path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 for i,r in enumerate(rows):
  path=r['path'];zs.setdefault(path,zipfile.ZipFile(path)) if path not in zs else None
  a=read(zs[path],r['name']);pts=stream_detect(cli,a)
  is_shot=r['kind']=='one-shot' or r['pack'].startswith(('808','909')) or a.shape[1]<SR*.85
  if is_shot:
   if len(pts):points=[max(0,int(pts[0]))]
   else:
    # First attack fallback for low level or long fade, no label-dependent threshold.
    en=np.max(abs(a),axis=0);q=np.flatnonzero(en>en.max()*.025);points=[max(0,int(q[0])-32)] if len(q) else []
  else:
   if len(pts)>24:pts=pts[np.sort(rng.choice(len(pts),24,replace=False))]
   points=list(pts)
  shots=[]
  for st in points:
   # Read complete context, not zero out at the next unrelated onset.
   w=cut(a,st,min(a.shape[1],st+L))
   if w is not None:shots.append(w)
  if shots:pools[r['split']][r['cat']].append(shots);counts[r['split'],r['cat']]+=len(shots)
  if (i+1)%100==0:print('C++ segmented',i+1,'/',len(rows),flush=True)
 cli.stdin.close();cli.wait()
 # Mixed organic tops: only unlabeled context, never one-hot labels or negatives.
 bg=[]
 for a in audit['inventory']:
  if a['proposed_role']!='requires_multilabel_annotation':continue
  path=str(base/'upload'/a['bank']);zs.setdefault(path,zipfile.ZipFile(path)) if path not in zs else None
  wave=read(zs[path],a['member'])
  for st in rng.integers(0,max(1,wave.shape[1]-L),size=3):
   w=cut(wave,int(st),int(st)+L)
   if w is not None:bg.append(w)
 for z in zs.values():z.close()
 print('pools recordings',[[len(x) for x in p] for p in pools], 'shots',[[counts[s,k] for k in range(C)] for s in range(4)],'unlabelled organic contexts',len(bg),flush=True)
 json.dump({'recordings':[[len(x) for x in p] for p in pools], 'events':[[counts[s,k] for k in range(C)] for s in range(4)],'unlabelled_organic_contexts':len(bg),'strict_pack_holdout':'Tech House Tops, Hats and Background Loops.zip; labels not yet available; metrics below not from this pack.'},open(out/'pool_counts.json','w'),indent=2)
 return pools,bg
def create_data(pools,bg,out,ns):
 rng=np.random.default_rng(9378)
 # Reverberation responses are signal-processing filters, not synthetic drums.
 # Long decays are convolved with recordings (only the observation window is cropped).
 ir=[]
 for j in range(48):
  rt=float(rng.uniform(.22,2.4));pd=int(rng.uniform(0,.035)*SR); n=int(min(1.0,rt)*SR)
  h=rng.normal(size=n).astype(np.float32)*np.exp(-np.arange(n,dtype=np.float32)*6.908/(rt*SR))
  h=signal.sosfilt(signal.butter(1,rng.uniform(3500,15000),fs=SR,output='sos'),h).astype(np.float32)
  h=np.pad(h,(pd,0));h[:pd]=0;h/=max(float(np.sqrt(np.sum(h*h))),1e-8);ir.append(h)
 def choose(s,k):
  pp=pools[s][k];a=pp[rng.integers(len(pp))];return a[rng.integers(len(a))].copy()
 def aug(x,kind):
  if kind==1:x=signal.sosfilt(signal.butter(2,float(rng.uniform(800,15000)),fs=SR,output='sos'),x,axis=-1)
  if kind==2:x=signal.sosfilt(signal.butter(2,float(rng.uniform(70,1700)),fs=SR,btype='highpass',output='sos'),x,axis=-1)
  if kind==3:x=np.tanh(x*float(rng.uniform(.45,2.5)))
  if kind==4:
   h=ir[rng.integers(len(ir))];wet=float(rng.uniform(.07,.55));x=(1-wet)*x+wet*signal.fftconvolve(x,h[None,:],axes=-1)[:,:L]
  if kind==5:
   d=int(rng.uniform(.025,.16)*SR);x[:,d:]+=x[:,:-d]*float(rng.uniform(.15,.55))
  if kind==6:
   pos=np.arange(L)*rng.uniform(.89,1.12);x=np.stack([np.interp(pos,np.arange(L),c,right=0) for c in x])
  if kind==7:x=np.sign(x)*abs(x)**float(rng.uniform(.62,.95))
  if kind==8:
   mid=x.mean(0);side=(x[0]-x[1])/2*float(rng.uniform(.3,1.3));x=np.stack([mid+side,mid-side])
  if rng.random()<.30:x[rng.integers(2)]*=rng.uniform(.6,1)
  return normal(x)
 def lbl(k,y,m):
  y[k]=1
  if k in (0,1,2):
   y[2]=1
   if k==2:
    if y[0]==0:m[0]=0
    if y[1]==0:m[1]=0
   else:m[k]=1
  if k in (6,7):y[16]=1
 def make(s,n):
  # Scored outputs require evidence in all evaluation splits; classes not
  # supported in every split can still be learned as negative/confuser context.
  avail=[k for k in range(16) if pools[s][k]]
  pri=[k for k in PRIOR if k in avail]
  Xs=[];Ys=[];Ms=[];As=[];Mix=[];waves=[]
  for st in range(0,n,128):
   N=min(128,n-st);X=np.zeros((N,2,L),np.float32);Y=np.zeros((N,C),np.float32);M=np.ones((N,C),np.float32);A=np.zeros(N,np.int8);mix=np.zeros(N,np.int8)
   for j in range(N):
    k=int(rng.choice(pri if rng.random()<.8 else avail));kind=int(rng.integers(9));A[j]=kind
    x=aug(choose(s,k),kind);lbl(k,Y[j],M[j])
    # Overlaps use genuine source recordings, onset jitter and level variation.
    if rng.random()<.62:
     for _ in range(1+int(rng.random()<.22)):
      candidates=[v for v in avail if v!=k and not Y[j,v]]
      k2=int(rng.choice(candidates));off=int(rng.integers(0,800))
      x[:,off:]+=aug(choose(s,k2),int(rng.integers(9)))[:,:L-off]*10**(rng.uniform(-13,2)/20);lbl(k2,Y[j],M[j]);mix[j]=1
    # Add real mixed organic context without falsely marking any unknown
    # background class as absent. Only the known overlaid positive is supervised.
    if s==0 and bg and rng.random()<.09:
     x+=bg[rng.integers(len(bg))]*10**(rng.uniform(-21,-10)/20)
     M[j]*=Y[j];mix[j]=2
    # A subsequent hit may occur in the full context; simulate interrupted
    # observations, but do not change the semantic subtype or decay itself.
    if rng.random()<.18:
     end=int(rng.uniform(.05,.42)*SR);x[:,end:]=0;x[:,end-80:end]*=np.linspace(1,0,80)
    X[j]=normal(x)
   Xs.append(feat(X));Ys.append(Y);Ms.append(M);As.append(A);Mix.append(mix)
   if s!=0:waves.append(X)
   if st%4096==0:print('examples split',s,st,'/',n,flush=True)
  result={k:np.concatenate(v) for k,v in [('X',Xs),('Y',Ys),('M',Ms),('A',As),('mix',Mix)]}
  if s!=0:np.save(out/f'waves{s}.npy',np.concatenate(waves))
  np.savez(out/f'data{s}.npz',**result)
 for s,n in enumerate(ns):make(s,n)
def metrics(y,p,m,th,active):
 pred=p>=th; pred=pred.astype(int)
 res={}
 for k in active:
  ok=m[:,k]>0;yt=y[ok,k];pt=pred[ok,k];tp=int(np.sum(yt*pt));fp=int(np.sum((1-yt)*pt));fn=int(np.sum(yt*(1-pt)))
  res[NAMES[k]]=dict(f1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),support=int(yt.sum()),n=int(len(yt)))
 return dict(macro_f1=float(np.mean([v['f1'] for v in res.values()])),classes=res)
def threshold(y,p,m,active):
 th=np.full(C,.5,dtype=np.float32)
 for k in active:
  ok=m[:,k]>0;yt=y[ok,k];pp=p[ok,k]
  scores=[]
  for t in np.arange(.15,.86,.025):
   pt=pp>=t;s=2*np.sum(yt*pt)/max(1,yt.sum()+pt.sum());scores.append((s,-abs(t-.5),t))
  th[k]=max(scores)[2]
 return th
def train(out,epochs=26):
 d=[np.load(out/f'data{s}.npz') for s in range(4)]
 X,Y,M=[d[0][k] for k in ('X','Y','M')];mu=X.mean(0);sd=np.maximum(X.std(0),.12)
 XX=[np.clip((a['X']-mu)/sd,-25,25) for a in d];X=XX[0]
 active=[k for k in range(C) if all(np.sum(a['Y'][:,k]*a['M'][:,k])>=10 for a in d)]
 print('active evaluated',active,flush=True)
 rng=np.random.default_rng(9391);K=192;J=96
 W=[(rng.standard_normal((D,K))*np.sqrt(2/D)).astype(np.float32),(rng.standard_normal((K,J))*np.sqrt(2/K)).astype(np.float32),(rng.standard_normal((J,C))*np.sqrt(2/J)).astype(np.float32)]
 b=[np.zeros(K,np.float32),np.zeros(J,np.float32),np.zeros(C,np.float32)];pars=W+b;m=[np.zeros_like(p) for p in pars];v=[np.zeros_like(p) for p in pars]
 pos=np.clip(((M*(1-Y)).sum(0))/np.maximum((M*Y).sum(0),1),1,12)**.48
 focus=np.array([1.5,1.5,1.6,1.7,1.25,1.25,1.5,1.5,.4,1.3,.35,.35,.15,.15,.15,1,1.2],np.float32)
 sig=lambda q:1/(1+np.exp(-np.clip(q,-25,25)))
 def predict(x):return sig(np.maximum(0,np.maximum(0,x@W[0]+b[0])@W[1]+b[1])@W[2]+b[2])
 best=None;step=0;pri=[k for k in PRIOR if k in active];hist=[]
 for ep in range(epochs):
  order=rng.permutation(len(X))
  for st in range(0,len(X),256):
   ids=order[st:st+256];xx=X[ids].copy();yy=Y[ids];mask=M[ids]
   xx*=((rng.random(xx.shape)>.035)/.965).astype(np.float32)
   h0=xx@W[0]+b[0];h=np.maximum(0,h0);d1=(rng.random(h.shape)>.12).astype(np.float32)/.88;h*=d1
   z0=h@W[1]+b[1];z=np.maximum(0,z0);d2=(rng.random(z.shape)>.12).astype(np.float32)/.88;z*=d2
   p=sig(z@W[2]+b[2]);delta=((p-yy)*np.where(yy>0,pos,1)*mask*focus/len(ids)).astype(np.float32)
   dz=(delta@W[2].T)*(z0>0)*d2;dh=(dz@W[1].T)*(h0>0)*d1
   gs=[xx.T@dh+.00012*W[0],h.T@dz+.00012*W[1],z.T@delta+.00012*W[2],dh.sum(0),dz.sum(0),delta.sum(0)]
   step+=1;lr=.0014*(.35+.65*np.cos(np.pi*ep/(2*epochs)))
   for i,(par,g) in enumerate(zip(pars,gs)):
    m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g;par-=lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1.e-7)
  p=predict(XX[1]);th=threshold(d[1]['Y'],p,d[1]['M'],pri);a=metrics(d[1]['Y'],p,d[1]['M'],th,pri)
  hist.append(a['macro_f1'])
  print('epoch',ep+1,'priority_val',round(a['macro_f1'],4),{k:round(x['f1'],3) for k,x in a['classes'].items()},flush=True)
  if best is None or a['macro_f1']>best[0]:
   best=(a['macro_f1'],[q.copy() for q in pars],ep+1)
   np.savez(out/'checkpoint.npz',mean=mu,scale=sd,w1=W[0],w2=W[1],w3=W[2],b1=b[0],b2=b[1],b3=b[2])
  elif ep-best[2]>=7:break
 for par,z in zip(pars,best[1]):par[:]=z
 # Separate calibration recordings; never choose thresholds on held-out test.
 p=[predict(x) for x in XX[1:]]
 th=threshold(d[2]['Y'],p[1],d[2]['M'],active)
 # Store quantized-equivalent probabilities, to verify using C++ later.
 for i in range(3):np.save(out/f'candidate_probs{i+1}.npy',p[i])
 np.savez(out/'model.npz',mean=mu,scale=sd,w1=W[0],w2=W[1],w3=W[2],b1=b[0],b2=b[1],b3=b[2],threshold=th,active=active)
 val=metrics(d[1]['Y'],p[0],d[1]['M'],th,pri);cal=metrics(d[2]['Y'],p[1],d[2]['M'],th,pri);test=metrics(d[3]['Y'],p[2],d[3]['M'],th,pri)
 result={'epoch':best[2],'active':active,'priority':pri,'val':val,'cal':cal,'test':test,'all_active_test':metrics(d[3]['Y'],p[2],d[3]['M'],th,active),'test_reverb':metrics(d[3]['Y'][d[3]['A']==4],p[2][d[3]['A']==4],d[3]['M'][d[3]['A']==4],th,pri),'test_overlap':metrics(d[3]['Y'][d[3]['mix']==1],p[2][d[3]['mix']==1],d[3]['M'][d[3]['mix']==1],th,pri),'validation_history':hist}
 json.dump(result,open(out/'candidate_metrics.json','w'),indent=2);print('TEST',json.dumps(test),flush=True)
if __name__=='__main__':
 base=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(exist_ok=True)
 if not (out/'data3.npz').exists():
  rows,audit=load_manifest(base,out);pools,bg=build_pools(rows,audit,out/'groove_cli',base,out);create_data(pools,bg,out,[20000,1600,1600,2000])
 train(out)
