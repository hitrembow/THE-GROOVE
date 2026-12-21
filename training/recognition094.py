"""Research extension: authentic layered clap/snare and labelled hat banks.
No source audio, sample names, per-recording features or private manifests exported.
Vol.1 and specified EDM folder families frozen before fitting. New source group
holdout is independent of 0.9.2/0.9.3 to the extent of normalized PCM comparison.
"""
import os,sys,io,zipfile,hashlib,json,re,warnings,collections,struct,subprocess
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from recognition093 import feat,normal,cut,stream_detect,read,metrics,C,NAMES,PRIOR,L,SR
import recognition092 as old
warnings.filterwarnings('ignore')
P=[0,1,2,3,4,5,6,7]
def label(kind):
 y=np.zeros(C,np.float32);m=np.ones(C,np.float32)
 if kind=='open':y[[0,2]]=1
 elif kind=='closed':y[[1,2]]=1
 elif kind=='hat':y[2]=1;m[:2]=0
 elif kind=='shaker':y[3]=1
 elif kind=='clap':y[4]=1
 elif kind=='snare':y[5]=1
 elif kind=='layer':y[[4,5]]=1
 elif kind=='ride':m[:]=0;m[:4]=1 # confuser only, no synthetic ride/crash label
 elif kind=='hybrid':m[:]=0 # shaker-hat ambiguity, no false binary labels
 elif kind.startswith('old'):
  k=int(kind[3:]);y[k]=1
  if k in (0,1,2):y[2]=1
  if k==2:m[:2]=0
  if k in (6,7):y[16]=1
 else:raise ValueError(kind)
 return y,m
def category(path,name):
 u=Path(name).name.lower();folder=str(Path(name).parent).lower()
 if path.startswith('EDM'):
  return ('layer' if 'clap layer snares' in folder else 'clap' if 'claps_frk' in folder else 'snare'),False
 if 'shaker_hat' in u:return 'hybrid',False
 if 'ride_loop' in u:return 'ride',True
 if 'shaker' in u:return 'shaker','loop' in u
 if 'closed' in u:return 'closed',False
 if 'open' in u:return 'open',False
 return 'hat',True
def sigwave(a,sr):
 x=a[:,np.argmax(np.sum(a*a,axis=0))];n=min(len(x),int(.8*sr))
 x=x[:n];e=np.max(abs(x));st=np.flatnonzero(abs(x)>e*.03)
 if len(st):x=x[max(0,st[0]-int(sr*.001)):]
 g=np.gcd(sr,11025);x=signal.resample_poly(x,11025//g,sr//g)
 z=np.zeros(3072,np.float32);z[:min(len(x),len(z))]=x[:len(z)];z/=max(float(np.linalg.norm(z)),1e-8)
 return z
def audit(base,out,prev):
 rows=[];fp=[];seen=set(r['key'] for r in prev);dup=0;bad=0;known=set()
 for path in sorted((base/'upload').glob('*.zip')):
  if not path.name.startswith(('EDM Snares','Hats Vol.')):continue
  with zipfile.ZipFile(path) as z:
   for name in sorted(z.namelist()):
    if not name.lower().endswith('.wav') or name.startswith('__MACOSX/') or Path(name).name.startswith('._'):continue
    try:sr,a=old.decode(z.read(name))
    except Exception:bad+=1;continue
    if not len(a) or not np.isfinite(a).all() or np.max(abs(a))<=1e-8:bad+=1;continue
    key=hashlib.sha256(np.round(a*32767).astype('<i2').tobytes()+str(sr).encode()).hexdigest()
    if key in seen or key in known:dup+=1;continue
    known.add(key);kind,loop=category(path.name,name)
    folder=Path(name).parent.name
    rows.append(dict(path=str(path),pack=path.name,name=name,folder=folder,kind=kind,loop=loop,key=key,seconds=len(a)/sr,sr=sr))
    fp.append(sigwave(a,sr))
 # Near-duplicate screening across this intake: near-identical early waveforms
 # at 11.025 kHz, gain/polarity differences and offsets <= ~1ms.
 Q=np.stack(fp);n=len(Q);parent=list(range(n))
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 def merge(i,j):
  i,j=root(i),root(j)
  if i!=j:parent[max(i,j)]=min(i,j)
 sim=np.abs(Q@Q.T)
 for shift in (1,2,4,8,12):
  s=np.abs(Q[:,shift:]@Q[:,:-shift].T);sim=np.maximum(sim,np.maximum(s,s.T))
 for i,j in zip(*np.where(np.triu(sim>=.985,1))):merge(int(i),int(j))
 groups=collections.defaultdict(list)
 for i,r in enumerate(rows):
  g=root(i);r['group']=g;groups[g].append(r)
 rng=np.random.default_rng(9455)
 # Frozen complete Vol.1; entire EDM impact-clap and short-impact-snare folders;
 # additional held-out layer/shaker one-shots as intra-bank source groups.
 for r in rows:
  r['split']=3 if r['pack'].startswith('Hats Vol.1') or ('EDM' in r['pack'] and ('Impact Claps' in r['folder'] or 'Short Impact Snares' in r['folder'])) else 0
 for tag,goal in [('layer',12),('shaker',3)]:
  eligible=[g for g,v in groups.items() if all(x['split']==0 for x in v) and all(x['kind']==tag and not x['loop'] for x in v)]
  rng.shuffle(eligible);ct=0
  for g in eligible:
   if ct>=goal:break
   for r in groups[g]:r['split']=3;ct+=1
 # Any cross-partition near-identical waveform is held out as a group.
 for v in groups.values():
  if any(r['split']==3 for r in v):
   for r in v:r['split']=3
 # Reserve train-side source groups for model choice and calibration.
 for kind in ('open','closed','hat','shaker','ride','clap','snare','layer'):
  gs=[g for g,v in groups.items() if all(r['split']==0 and r['kind']==kind for r in v)]
  rng.shuffle(gs);n=len(gs)
  if n>=5:
   nv=max(1,int(round(n*.15)));nc=max(1,int(round(n*.12)))
   for split,gg in [(1,gs[:nv]),(2,gs[nv:nv+nc])]:
    for g in gg:
     for r in groups[g]:r['split']=split
 counts={str(s):dict(collections.Counter(r['kind'] for r in rows if r['split']==s)) for s in range(4)}
 summary={'zip_wavs':len(rows)+dup+bad,'unique_valid_new':len(rows),'exact_duplicate_prior_or_new':dup,'invalid':bad,'near_identical_waveform_groups':sum(len(v)>1 for v in groups.values()),'near_identical_copies':sum(len(v)-1 for v in groups.values()),'counts_by_split':counts,'sample_rates':dict(collections.Counter(r['sr'] for r in rows)),'duration_seconds':round(sum(r['seconds'] for r in rows),2),'split_protocol':'Vol.1 held out, Impact Claps and Short Impact Snares folders held out, selected layered/shaker one-shot groups held out; new train/val/cal group-disjoint. Near-identical waveform check within new intake; not comprehensive perceptual similarity across historical data.'}
 json.dump(rows,open(out/'private_new_split.json','w'));json.dump(summary,open(out/'audit094.json','w'),indent=2)
 print('NEW AUDIT',json.dumps(summary),flush=True);return rows
def pools(rows,prev,cli_path,out):
 rng=np.random.default_rng(9456);cli=subprocess.Popen([str(cli_path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 zips={};npools=[[] for _ in range(4)];opools=[[] for _ in range(4)]
 def get(r):
  p=r['path'];zips.setdefault(p,zipfile.ZipFile(p)) if p not in zips else None
  return read(zips[p],r['name'])
 def getevents(a,loop,cap):
  pts=stream_detect(cli,a)
  if not loop:
   if len(pts):pts=pts[:1]
   else:
    x=np.max(abs(a),axis=0);q=np.flatnonzero(x>x.max()*.025);pts=[max(0,int(q[0])-32)] if len(q) else []
  elif len(pts)>cap:pts=pts[np.sort(rng.choice(len(pts),cap,replace=False))]
  wins=[cut(a,int(st),min(a.shape[1],int(st)+L)) for st in pts]
  return [w for w in wins if w is not None]
 for i,r in enumerate(rows):
  w=getevents(get(r),r['loop'],14)
  if w:npools[r['split']].append((r['kind'],w,r['loop'],r['group']))
  if (i+1)%100==0:print('new segmented',i+1,flush=True)
 # Old hand drums and other relevant negative contexts, same frozen recording
 # split as 0.9.3. Never bring a diagnostic/test recording into train.
 for i,r in enumerate(prev):
  if r['cat'] not in (0,1,2,3,4,5,6,7,8,9,10,11,15):continue
  # Cap old pools by recording, preserving separate hand-drum sources.
  w=getevents(get(r),r['seconds']>=.85 and not r['pack'].startswith(('808','909')),4)
  if w:opools[r['split']].append(('old'+str(r['cat']),w,r['seconds']>=.85,r['group']))
  if (i+1)%200==0:print('historical context segmented',i+1,flush=True)
 cli.stdin.close();cli.wait()
 for z in zips.values():z.close()
 print('pool sizes',[[len(p),sum(len(q[1]) for q in p)] for p in npools],[[len(p),sum(len(q[1]) for q in p)] for p in opools],flush=True)
 return npools,opools
def datasets(npools,opools,out):
 rng=np.random.default_rng(9470)
 ir=[]
 for j in range(24):
  rt=float(rng.uniform(.25,1.8));n=int(min(.6,rt)*SR);h=rng.normal(size=n).astype(np.float32)*np.exp(-np.arange(n,dtype=np.float32)*6.908/(rt*SR))
  h=signal.sosfilt(signal.butter(1,rng.uniform(3500,15000),fs=SR,output='sos'),h).astype(np.float32)
  h=np.pad(h,(int(rng.uniform(0,.025)*SR),0));h/=max(float(np.linalg.norm(h)),1e-8);ir.append(h)
 def aug(x,kind):
  x=x.copy()
  if kind==1:x=signal.sosfilt(signal.butter(2,float(rng.uniform(1500,16500)),fs=SR,output='sos'),x,axis=-1)
  elif kind==2:x=signal.sosfilt(signal.butter(2,float(rng.uniform(60,1400)),fs=SR,btype='highpass',output='sos'),x,axis=-1)
  elif kind==3:x=np.tanh(x*float(rng.uniform(.45,2.4)))
  elif kind==4:
   wet=float(rng.uniform(.08,.50));x=(1-wet)*x+wet*signal.fftconvolve(x,ir[rng.integers(len(ir))][None,:],axes=-1)[:,:L]
  elif kind==5:
   d=int(rng.uniform(.025,.15)*SR);x[:,d:]+=x[:,:-d]*float(rng.uniform(.10,.45))
  elif kind==6:
   pos=np.arange(L)*rng.uniform(.90,1.11);x=np.stack([np.interp(pos,np.arange(L),c,right=0) for c in x])
  elif kind==7:x=np.sign(x)*abs(x)**float(rng.uniform(.6,.95))
  elif kind==8:
   mid=x.mean(0);side=(x[0]-x[1])/2*float(rng.uniform(.3,1.4));x=np.stack([mid+side,mid-side])
  return normal(x)
 def rec_sample(p):
  # Balance categories rather than allowing 100 clap variants to dominate.
  d=collections.defaultdict(list)
  for r in p:
   if r[0]!='hybrid':d[r[0]].append(r)
  ls=list(d);return d,ls
 def sample(d,ls):
  k=ls[rng.integers(len(ls))];rec=d[k][rng.integers(len(d[k]))];return rec
 def add(r,y,m):
  yy,mm=label(r[0])
  # Folder-labelled loop windows have weak instrument presence and unknown
  # other hits. For new generic loops train the family positive, not negatives.
  if r[2] and not r[0].startswith('old') and r[0]!='ride':mm=yy.copy()
  y0=y.copy()
  m[:]=np.minimum(m,mm);y[:]=np.maximum(y,yy);m[y>0]=1
 def batch(s,n):
  nd,nk=rec_sample(npools[s]);od,ok=rec_sample(opools[s]);hd=[k for k in ('old6','old7','old8') if k in od]
  XX=[];YY=[];MM=[];WW=[];mix=[]
  for st in range(0,n,128):
   N=min(128,n-st);w=np.zeros((N,2,L),np.float32);y=np.zeros((N,C),np.float32);m=np.ones((N,C),np.float32);mx=np.zeros(N,np.int8)
   for j in range(N):
    r=sample(nd,nk);w[j]=aug(r[1][rng.integers(len(r[1]))],int(rng.integers(9)));add(r,y[j],m[j])
    # Positive multilabel clap/snare samples have their native layering.
    if rng.random()<.66:
     # Real hand-drum context deliberately frequent: target the actual confusion.
     if hd and rng.random()<.58:rr=sample(od,hd)
     elif rng.random()<.50:rr=sample(od,ok)
     else:rr=sample(nd,nk)
     offset=int(rng.integers(0,800));x=aug(rr[1][rng.integers(len(rr[1]))],int(rng.integers(9)))
     w[j,:,offset:]+=x[:,:L-offset]*10**(rng.uniform(-14,2)/20);add(rr,y[j],m[j]);mx[j]=1
    w[j]=normal(w[j])
   XX.append(feat(w));YY.append(y);MM.append(m);mix.append(mx)
   if s!=0:WW.append(w)
   if st%4096==0:print('generated new',s,st,'/',n,flush=True)
  np.savez(out/f'data{s}.npz',X=np.concatenate(XX),Y=np.concatenate(YY),M=np.concatenate(MM),mix=np.concatenate(mix))
  if s!=0:np.save(out/f'waves{s}.npy',np.concatenate(WW))
 for s,n in enumerate([12000,1200,1200,2000]):batch(s,n)
 # Dry original holdout one-shots: one independently supplied WAV = one row.
 # Loops have only source-level weak category, never use as per-hit ground truth.
 ws=[];ys=[];ms=[];ks=[];loop_ws=[];loop_ids=[];loop_kinds=[]
 for r in npools[3]:
  k,ww,isloop,g=r
  if isloop:
   loop_kinds.append(k);i=len(loop_kinds)-1
   for w in ww:loop_ws.append(w);loop_ids.append(i)
  elif k!='hybrid':
   y,m=label(k);ws.append(ww[0]);ys.append(y);ms.append(m);ks.append(k)
 W=np.stack(ws);np.save(out/'original_waves.npy',W)
 np.savez(out/'original_test.npz',X=feat(W),Y=np.stack(ys),M=np.stack(ms),kind=np.array(ks))
 if loop_ws:
  lw=np.stack(loop_ws);np.save(out/'loop_waves.npy',lw)
  np.savez(out/'loop_test.npz',X=feat(lw),loop_id=np.array(loop_ids),kind=np.array(loop_kinds))
 print('original one-shots',collections.Counter(ks),'original loops',collections.Counter(loop_kinds),flush=True)
def get_encoder(src,name):
 t=''.join(p.read_text() for p in sorted(src.glob('Recognition092_*.inc')))
 start=t.index('namespace '+name+' {');end=t.index('\n}',start);q=t[start:end]
 D,K,J,O=map(int,re.search(r'D=(\d+),K=(\d+),J=(\d+),O=(\d+)',q).groups())
 def arr(k):return np.array([float(v.rstrip('f')) for v in re.search(r'float '+k+r'\[\]=\{(.*?)\};',q,re.S).group(1).split(',')],np.float32)
 def wt(i,shape):
  import base64
  s=float(re.search(r'float s'+str(i)+r'=(.*?);',q).group(1).rstrip('f'))
  raw=re.search(r'auto w'+str(i)+r'=decode\((.*?),\s*\d+\);',q,re.S).group(1)
  return np.frombuffer(base64.b64decode(''.join(re.findall(r'"([^"]+)"',raw))),np.int8).astype(np.float32).reshape(shape)*s
 return [arr('mean'),arr('scale'),wt(1,(D,K)),arr('b1'),wt(2,(K,J)),arr('b2'),wt(3,(J,O)),arr('b3')]
def embed(x,enc):
 r=[]
 for m,s,w1,b1,w2,b2,w3,b3 in enc:
  z=np.clip((x[:,:617]-m)/s,-30,30);h=np.maximum(0,z@w1+b1);a=np.maximum(0,h@w2+b2);lg=a@w3+b3;r.extend([a,lg])
 return np.concatenate([*r,x[:,617:]],1).astype(np.float32)
def load_np(f):return {k:v for k,v in np.load(f).items()}
def train(out,oldout,src):
 enc=[get_encoder(src,k) for k in ('general','specialist')];oldD=[load_np(oldout/f'data{s}.npz') for s in range(4)];newD=[load_np(out/f'data{s}.npz') for s in range(4)]
 od=[embed(x['X'],enc) for x in oldD];nd=[embed(x['X'],enc) for x in newD]
 # Historical and new data equally represented in the objective; do not allow
 # EDM style/one new bank to overwrite acoustic hand-drum knowledge.
 XX=np.concatenate([od[0],nd[0]]);yy=np.concatenate([oldD[0]['Y'],newD[0]['Y']]);mm=np.concatenate([oldD[0]['M'],newD[0]['M']])
 prior=np.load(oldout/'transfer_model.npz');mu=prior['mean'];sd=prior['scale']
 X=np.clip((XX-mu)/sd,-20,20);ox=[np.clip((x-mu)/sd,-20,20) for x in od[1:]];nx=[np.clip((x-mu)/sd,-20,20) for x in nd[1:]]
 # Candidate A: train new linear adapter; B: penalize movement away from
 # 0.9.3 adapter in frozen feature space. Prior-centered regularization preserves
 # knowledge, especially hand drums for which this intake has no new sources.
 modes=[('linear',.005),('prior_centered',.005)]
 models=[];results=[]
 def th_select(w,b):
  pv=[expit(ox[0]@w+b),expit(nx[0]@w+b),expit(ox[1]@w+b),expit(nx[1]@w+b)]
  ds=[oldD[1],newD[1],oldD[2],newD[2]];t=np.full(C,.5,np.float32)
  for k in P:
   vals=[]
   for threshold in np.arange(.15,.86,.025):
    fs=[]
    for p,d in zip(pv,ds):
     mask=d['M'][:,k]>0;Y=d['Y'][mask,k];pred=p[mask,k]>=threshold
     if np.sum(Y)>=8:fs.append(2*np.sum(Y*pred)/max(1,Y.sum()+pred.sum()))
    if fs:vals.append((.70*np.mean(fs)+.30*np.min(fs),-abs(threshold-.5),threshold))
   if vals:t[k]=max(vals)[2]
  # Candidate architecture selection on validation only; calibration thresholds
  # above use separate validation/calibration, never diagnostic or new test.
  v=[metrics(d['Y'],p,d['M'],t,P)['macro_f1'] for p,d in zip(pv[:2],ds[:2])]
  return t,float(np.mean(v))
 for mode,c in modes:
  W=np.zeros((X.shape[1],C),np.float32);b=np.zeros(C,np.float32)
  for k in range(C):
   ok=mm[:,k]>0;A=X[ok];Y=yy[ok,k]
   if len(set(Y))<2:continue
   bal=np.where(Y>0,np.sqrt(np.clip((len(Y)-Y.sum())/max(Y.sum(),1),1,12)),1).astype(np.float32)
   if mode=='linear':
    lr=LogisticRegression(C=c,max_iter=110,random_state=94).fit(A,Y,sample_weight=bal);W[:,k]=lr.coef_[0];b[k]=lr.intercept_[0]
   else:
    center=np.r_[prior['w'][:,k],prior['b'][k]].astype(np.float64);n=len(Y)
    # prior-centered shrinkage stronger for untouched hand drums
    lam=(1/c)/(float(np.sum(bal)));lam*=2.0 if k in (6,7,8,9,10,11,12,13,14,16) else .75
    def objective(q):
     w=q[:-1].astype(np.float32);bias=np.float32(q[-1]);z=A@w+bias;p=expit(z);e=(p-Y)*bal
     f=float(np.sum((np.logaddexp(0,z)-Y*z)*bal)/np.sum(bal)+.5*lam*np.dot(q-center,q-center))
     g=np.r_[A.T@e,np.sum(e,dtype=np.float64)]/np.sum(bal)+lam*(q-center)
     return f,g.astype(np.float64)
    fit=minimize(objective,center,jac=True,method='L-BFGS-B',options={'maxiter':65,'ftol':1e-6,'gtol':1e-5});W[:,k]=fit.x[:-1];b[k]=fit.x[-1]
  th,score=th_select(W,b);models.append((W,b,th));results.append(score);print('candidate',mode,score,flush=True)
 i=int(np.argmax(results));W,b,t=models[i];np.savez(out/'transfer_model.npz',mean=mu,scale=sd,w=W,b=b,threshold=t,active=np.array(P))
 for name,Xs,dset in [('old',ox,oldD),('new',nx,newD)]:
  for s,x in enumerate(Xs,1):np.save(out/f'{name}_probs{s}.npy',expit(x@W+b))
  print(name,'val',metrics(dset[1]['Y'],expit(Xs[0]@W+b),dset[1]['M'],t,P)['macro_f1'],flush=True)
 json.dump({'candidate_selected':modes[i][0],'validation_macro':dict(zip([m[0] for m in modes],results)),'test_not_used_for_selection':True},open(out/'training_selection.json','w'),indent=2)
if __name__=='__main__':
 base=Path(sys.argv[1]).resolve();out=base/'research094';prev=base/'research093';out.mkdir(exist_ok=True)
 if not (out/'data3.npz').exists():
  oldrows=json.loads((prev/'private_split.json').read_text());nr=audit(base,out,oldrows)
  p,o=pools(nr,oldrows,prev/'groove_cli093',out);datasets(p,o,out)
 train(out,prev,base/'TheGroove'/'src')
