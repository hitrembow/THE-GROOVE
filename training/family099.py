"""Grouped separation research: real recorded audio, known linear pairs.
Mixed top loops supply *only* kick/no-kick supervision, never fabricated
labels for their other instruments. Existing source-group partitions retained.
"""
import json,sys,zipfile,collections
from pathlib import Path
import numpy as np
from scipy import fft,signal
from handdrum096 import get_pools,read,SR
from kick098 import transform
N=2048;H=512;B=64;L=N+8*H;CTX=(-4,-1,0,1,4);D=325;C=7
NAMES=['Kick','Hats','Shaker/Tambourine','Clap/Snare','Conga/Bongo','Toms','Other']
M=np.eye(B,dtype='f4')[np.clip(np.searchsorted(np.r_[np.linspace(0,350,17),np.geomspace(350,22050,49)[1:]],np.arange(N//2+1)*SR/N,side='right')-1,0,B-1)]
win=np.hanning(N).astype('f4')
def group(k):
 if k=='old9':return 0
 if k in ('old0','old1','old2','open','closed','hat'):return 1
 if k in ('shaker','old3'):return 2
 if k in ('old4','old5','clap','snare','layer'):return 3
 if k in ('old6','old7'):return 4
 if k=='old10':return 5
 return 6
def feat(a):
 # (batch, channel, sample)
 f=np.stack([a[:,:, (t+4)*H:(t+4)*H+N]*win for t in CTX],1)
 p=(abs(fft.rfft(f,axis=-1))**2).mean(2)@M
 e=p.sum(-1,keepdims=True)
 return np.concatenate([np.log(np.maximum(p/(e+1e-12),1e-7)),np.log(np.maximum(e/(e.max(1,keepdims=True)+1e-12),1e-7))],-1).reshape(len(a),D)
def targets(a):
 return ((abs(fft.rfft(a[:,:,:,4*H:4*H+N]*win,axis=-1))**2).mean(2)@M).transpose(0,2,1)
def excerpt(w,rng,native=False,aligned=False):
 if native:st=rng.integers(0,max(1,w.shape[-1]-L+1))
 else:st=rng.integers(-3000,3500) if not aligned else rng.integers(-2500,-500)
 t=st+np.arange(L)*rng.uniform(.86,1.15) if rng.random()<.3 else st+np.arange(L)
 z=np.stack([np.interp(t,np.arange(len(c)),c,left=0,right=0) for c in w]).astype('f4')
 typ=rng.integers(6)
 if typ==1:z=signal.sosfilt(signal.butter(1,rng.uniform(400,10500),fs=SR,output='sos'),z,axis=-1)
 if typ==2:z=signal.sosfilt(signal.butter(1,rng.uniform(40,400),btype='highpass',fs=SR,output='sos'),z,axis=-1)
 if typ==3:z=np.tanh(z*rng.uniform(.25,2))
 if typ==4:
  delay=int(rng.uniform(.012,.065)*SR);z[:,delay:]+=z[:,:-delay]*rng.uniform(.1,.45)
 if typ==5:
  # reverberation of recorded signal, decaying stereo multi-tap reflections
  for d in (.009,.017,.031,.048,.077,.102):
   i=int(d*SR);z[:,i:]+=z[:,:-i]*rng.uniform(.025,.16)
 z=z/max(float(np.sqrt(np.mean(z*z))),1e-5)*10**rng.uniform(-1.3,0)
 return z.astype('f4')
def build(base,out):
 P,loops=get_pools(base,out);rng=np.random.default_rng(991301)
 pools=[collections.defaultdict(list) for _ in range(4)]
 for s in range(4):
  for k,v in P[s].items():pools[s][group(k)].extend((x,False) for x in v)
  pools[s][4].extend((x,True) for x,k in loops[s])
 # The exact 808 recording split used by 098, and 909 reserved.
 krng=np.random.default_rng(98201);perm=krng.permutation(len(P[0]['old9']))
 pools[0][0]=[(P[0]['old9'][i],False) for i in perm[:-10]]
 pools[1][0]=[(P[0]['old9'][i],False) for i in perm[-10:]]
 # Native instrument-specific hats/shakers, not mixed top loops.
 zs={}
 for r in json.load(open(base/'research094/private_new_split.json')):
  if not r['loop'] or r['kind'] not in ('hat','shaker'):continue
  path=r['path'];zs.setdefault(path,zipfile.ZipFile(path)) if path not in zs else None
  pools[r['split']][group(r['kind'])].append((read(zs[path],r['name']),True))
 for z in zs.values():z.close()
 with zipfile.ZipFile(base/'upload/Percussion Hands Vol.1 (The Groove).zip') as z:
  for r in json.load(open(base/'research097/private_inventory.json')):
   s=0 if r['class'] in ('Conga','Djembe') else 1 if r['class']=='Rebolo' else 3
   pools[s][4].append((read(z,r['name']),r['loop']))
 tops=np.load(base/'research098/top_waves.npz');inv=json.load(open(base/'research098/private_inventory.json'))
 # Use limited randomized windows with cycling each source at least once.
 summary={}
 for s,num,part in ((0,36000,9000),(1,3500,2000),(3,4500,3000)):
  G=pools[s];order={k:list(rng.permutation(len(v))) for k,v in G.items() if v}
  keys=list(order);used=collections.defaultdict(set)
  def pick(k):
   if not order[k]:order[k]=list(rng.permutation(len(G[k])))
   i=order[k].pop();used[k].add(int(i));return G[k][i]
  topids=[r['id'] for r in inv if r['split']==s];tw=[tops[str(i)] for i in topids]
  X=[];Y=[];W=[];Z=[]
  for start in range(0,num+part,48):
   n=min(48,num+part-start);a=np.zeros((n,C,2,L),'f4');partial=np.arange(start,start+n)>=num
   for j in range(n):
    if partial[j]:
     w=tw[(start+j-num)%len(tw)];a[j,6]=excerpt(w,rng,True)
     if (start+j)%2 and 0 in keys:
      v,native=pick(0);a[j,0]=excerpt(v,rng,native,True)*rng.uniform(.5,4)
    else:
     # Balanced anchor; add up to three other known sources.
     first=keys[(start+j)%len(keys)];others=[v for v in keys if v!=first]
     count=min(len(others),int(rng.choice([0,1,2,3],p=[.16,.34,.35,.15])))
     for k in [first]+list(rng.choice(others,count,replace=False)):
      w,native=pick(k);a[j,k]=excerpt(w,rng,native,bool(rng.random()<.65))
   mix=a.sum(1);pow=targets(a);e=pow.sum(-1);y=pow/(e[:,:,None]+1e-12)
   weight=np.sqrt(e);weight/=weight.sum(1,keepdims=True)+1e-12
   X.append(feat(mix));Y.append(y);W.append(weight);Z.append(partial)
   if start%4800==0:print('prepare',s,start,flush=True)
  np.savez(out/f'data{s}.npz',X=np.concatenate(X),Y=np.concatenate(Y),W=np.concatenate(W),partial=np.concatenate(Z))
  summary[s]={'known_windows':num,'partial_kick_windows':part,'source_counts':{NAMES[k]:len(G[k]) for k in keys},'used':{NAMES[k]:len(v) for k,v in used.items()},'top_loops':len(tw)}
 json.dump(summary,open(out/'dataset.json','w'),indent=2)
def train(out):
 rng=np.random.default_rng(991302);tr=np.load(out/'data0.npz');va=np.load(out/'data1.npz')
 x=tr['X'];y=tr['Y'];sw=tr['W'];part=tr['partial'];mu=x.mean(0);sd=np.maximum(x.std(0),.35)
 x=(x-mu)/sd;vx=(va['X']-mu)/sd;vy=va['Y'];vw=va['W'];vp=va['partial'];K=112;J=80;O=B*C
 W=[(rng.standard_normal((a,b))*np.sqrt(2/a)).astype('f4') for a,b in [(D,K),(K,J),(J,O)]];b=[np.zeros(z,'f4') for z in (K,J,O)]
 pars=W+b;mm=[np.zeros_like(p) for p in pars];vv=[np.zeros_like(p) for p in pars];step=0;best=None
 def forward(x):
  h=np.maximum(x@W[0]+b[0],0);z=np.maximum(h@W[1]+b[1],0);q=(z@W[2]+b[2]).reshape(-1,B,C);q-=q.max(-1,keepdims=True);p=np.exp(q);p/=p.sum(-1,keepdims=True);return h,z,p
 def evalset(X,Y,S,P):
  loss=[];errors=[];den=[]
  for i in range(0,len(X),256):
   sl=slice(i,i+256);q=forward(X[sl])[-1];a=Y[sl];w=S[sl];p=P[sl]
   ce=-(a*np.log(q+1e-8)).sum(-1);ce[p]=-(a[p,:,0]*np.log(q[p,:,0]+1e-8)+(1-a[p,:,0])*np.log(1-q[p,:,0]+1e-8))
   loss.extend((ce*w).sum(-1))
   mask=~p;errors.append((np.abs(q[mask]-a[mask])*w[mask,:,None]).sum((0,1)));den.append((a[mask]*w[mask,:,None]).sum((0,1)))
  return {'loss':float(np.mean(loss)),'family_relative_abs_mask_error':dict(zip(NAMES,(np.sum(errors,0)/np.maximum(np.sum(den,0),1e-7)).tolist()))}
 for ep in range(16):
  order=rng.permutation(len(x))
  for i in range(0,len(x),256):
   ids=order[i:i+256];xx=x[ids];a=y[ids];w=sw[ids];p=part[ids];h,z,q=forward(xx);g=q-a
   # Bernoulli loss of kick only: non-kick sources in top remain unknown.
   if p.any():
    d=q[p,:,0]-a[p,:,0];g[p]=-d[:,:,None]*q[p]/np.maximum(1-q[p,:,0,None],1e-6);g[p,:,0]=d
   g=(g*w[:,:,None]/len(ids)).reshape(-1,O)
   dz=(g@W[2].T)*(z>0);dh=(dz@W[1].T)*(h>0);grads=[xx.T@dh,h.T@dz,z.T@g,dh.sum(0),dz.sum(0),g.sum(0)]
   step+=1
   for k,(v,d) in enumerate(zip(pars,grads)):
    mm[k]=.9*mm[k]+.1*d;vv[k]=.999*vv[k]+.001*d*d;v-=.001*(mm[k]/(1-.9**step))/(np.sqrt(vv[k]/(1-.999**step))+1e-7)
  m=evalset(vx,vy,vw,vp);print('epoch',ep+1,m,flush=True)
  if best is None or m['loss']<best[0]:best=(m['loss'],ep+1,[q.copy() for q in pars],m)
  elif ep+1-best[1]>=4:break
 for v,q in zip(pars,best[2]):v[:]=q
 te=np.load(out/'data3.npz');m=evalset((te['X']-mu)/sd,te['Y'],te['W'],te['partial'])
 np.savez(out/'model.npz',mean=mu,scale=sd,w1=W[0],w2=W[1],w3=W[2],b1=b[0],b2=b[1],b3=b[2])
 json.dump({'selection_epoch':best[1],'validation':best[3],'reserved_diagnostic':m,'note':'Historical holdouts reused for comparison; no new independent corpus. Mask error only, not detection F1 or end-to-end separation.'},open(out/'metrics.json','w'),indent=2)
 print('done',m,flush=True)
if __name__=='__main__':
 base=Path(sys.argv[1]).resolve();out=base/'research099'
 if not (out/'data3.npz').exists():build(base,out)
 train(out)
