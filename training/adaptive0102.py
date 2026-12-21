"""Offline Adaptive Learning experiment. Only authorized recorded audio.
New arrangements have exact isolated sources; inferred rhythm templates from
isolated loops are weak timing labels. Mixed top loops labeled only no-kick.
No private audio, file names, pattern exemplars or tensors distributed.
Training, calibration, final diagnostic use existing source-group partitions;
older models have been exposed to portions of the historical corpus."""
import os,sys,json,collections,zipfile,re,hashlib,time
from pathlib import Path
import numpy as np
from scipy import signal,ndimage,fft
from scipy.special import expit
from family099 import group,NAMES,feat,targets,L,H,N
from handdrum096 import get_pools,frames,match,stats,peaks,HOP,SR,read
BASE=Path(sys.argv[1]).resolve();OUT=BASE/'research0102';OUT.mkdir(exist_ok=True)
C=6; D=528
def normalize(x):
    return (x/max(float(np.sqrt(np.mean(x[:,:min(x.shape[1],2205)]**2))),1e-5)).astype('f4')
def dsp(x,rng,kind):
    x=x.copy()
    if kind==1:x=signal.sosfilt(signal.butter(1,rng.uniform(500,12000),fs=SR,output='sos'),x,axis=-1)
    if kind==2:x=signal.sosfilt(signal.butter(1,rng.uniform(60,700),btype='highpass',fs=SR,output='sos'),x,axis=-1)
    if kind==3:x=np.tanh(x/max(float(abs(x).max()),1e-7)*rng.uniform(.8,2.4))
    if kind==4:
        for d in (.014,.029,.047,.081,.123):
            dt=int(d*SR)
            if dt<x.shape[-1]:x[:,dt:]+=x[:,:-dt]*rng.uniform(.05,.25)
    if kind==5:
        dt=int(rng.uniform(.022,.11)*SR)
        if dt<x.shape[-1]:x[:,dt:]+=x[:,:-dt]*rng.uniform(.15,.55)
    if kind==6:
        t=np.arange(x.shape[-1])*rng.uniform(.82,1.21);x=np.stack([np.interp(t,np.arange(len(y)),y,left=0,right=0) for y in x])
    if kind==7:
        m=x.mean(0);s=(x[0]-x[1])/2*rng.uniform(.5,1.4);x=np.stack([m+s,m-s])
    if x.shape[-1]>=80:x[:,-80:]*=np.linspace(1,0,80)
    return normalize(x.astype('f4'))
def rhythm(x,bpm):
    # Flux on recorded isolated source only. Weak annotations never used to
    # claim independent onset accuracy.
    z=signal.resample_poly(x,1,2,axis=-1);z/=max(float(abs(z).max()),1e-7)
    _,t,p=signal.stft(z,SR//2,nperseg=256,noverlap=192,axis=-1,boundary='zeros')
    q=np.sqrt(np.mean(abs(p)**2,axis=0));e=np.sqrt(np.mean(q*q,axis=0))
    f=np.maximum(0,np.diff(np.log1p(150*q),axis=1,prepend=0)).mean(0)+.4*np.maximum(0,np.diff(e,prepend=0))/max(float(e.max()),1e-9)
    f=np.maximum(0,f-.58*ndimage.median_filter(f,size=17))
    i,_=signal.find_peaks(f,distance=max(1,int(.022/(t[1]-t[0]))),prominence=max(.006,np.percentile(f,83)*.22),height=max(.009,np.percentile(f,70)*.45))
    if abs(z[:,:220]).max()>.08:i=np.unique(np.r_[0,i])
    if len(i)<2:return [],[]
    pos=np.array(t[i]*SR,dtype=int);r=[]
    for s in pos:
        a=x[:,max(0,s-100):min(x.shape[1],s+650)]
        r.append(np.sqrt(np.mean(a*a)) if a.size else 0)
    r=np.clip(np.array(r)/max(float(np.percentile(r,95)),1e-8),.05,1)
    bars=round(x.shape[-1]/SR*bpm/240);times=pos/SR*bpm/60
    pats=[]
    for b in range(bars):
        kk=(times>=b*4)&(times<(b+1)*4)
        if kk.sum()>=2:pats.append(np.stack([times[kk]-b*4,r[kk]],axis=1).astype('f4'))
    return pats,pos
def pools():
    old,unused=get_pools(BASE,OUT);P=[collections.defaultdict(list) for _ in range(4)];R=[collections.defaultdict(list) for _ in range(4)]
    for s in range(4):
        for k,v in old[s].items():P[s][2 if k=='old15' else group(k)].extend(v)
    perm=np.random.default_rng(98201).permutation(len(P[0][0]));ks=P[0][0];P[0][0]=[ks[i] for i in perm[:-10]];P[1][0]=[ks[i] for i in perm[-10:]]
    rows=[]
    for r in json.load(open(BASE/'research093/private_split.json')):
        if r['seconds']>=1.2 and not r['pack'].startswith(('808','909')) and r['cat'] in (0,1,2,3,4,5,6,7,10,15):
            rows.append((r['path'],r['name'],r['split'],2 if r['cat']==15 else group('old'+str(r['cat'])),None))
    for r in json.load(open(BASE/'research094/private_new_split.json')):
        if r['loop'] and r['kind'] in ('hat','shaker'):rows.append((r['path'],r['name'],r['split'],group(r['kind']),None))
    for r in json.load(open(BASE/'research097/private_inventory.json')):
        s=0 if r['class'] in ('Conga','Djembe') else 1 if r['class']=='Rebolo' else 3
        path=str(BASE/'upload/Percussion Hands Vol.1 (The Groove).zip')
        rows.append((path,r['name'],s,4,r['bpm'] if r['loop'] else -1))
    seen=set();zs={};count=collections.Counter();derived=collections.Counter()
    for path,name,s,k,hint in sorted(rows,key=lambda a:-a[2]):
        if path not in zs:zs[path]=zipfile.ZipFile(path)
        x=read(zs[path],name)
        sha=hashlib.sha256(np.round(x/max(float(abs(x).max()),1e-8)*32767).astype('<i2').tobytes()).digest()
        if sha in seen:continue
        seen.add(sha)
        if hint==-1:
            P[s][k].append(normalize(x[:,:int(.7*SR)]));continue
        dur=x.shape[-1]/SR
        fr=re.findall(r'(?<!\d)([6789]\d|1[0-9]\d|200)\s*[-_ ]?bpm',Path(name).stem,re.I)
        bpm=float(hint or (fr[0] if fr else min((b*60/dur for b in (4,8,16,32,64) if 75<b*60/dur<170),key=lambda b:abs(b-126),default=0)))
        if bpm<=0 or abs(dur*bpm/60-round(dur*bpm/240)*4)>.18:continue
        pats,pos=rhythm(x,bpm);R[s][k].extend(pats);count[s,k]+=bool(pats)
        # More authentic isolated hat/shaker articulations, extracted only from
        # folder-labeled single-family loops. Weak boundary, not clean stem proof.
        if k in (1,2):
            for j,p in enumerate(pos):
                e=min(x.shape[-1],int(p+.24*SR),int(pos[j+1]) if j+1<len(pos) else x.shape[-1])
                p=max(0,int(p-.004*SR))
                if e-p<.045*SR:continue
                q=x[:,p:e].copy()
                if np.sqrt(np.mean(q[:,:int(.02*SR)]**2))<.005*max(float(abs(x).max()),1e-6):continue
                q[:,-min(160,q.shape[-1]):]*=np.linspace(1,0,min(160,q.shape[-1]));P[s][k].append(normalize(q));derived[s,k]+=1
    for z in zs.values():z.close()
    info={'source_pool_entries':{str(s):{NAMES[k]:len(v) for k,v in p.items()} for s,p in enumerate(P)},'rhythm_loops':{str(s):{NAMES[k]:int(count[s,k]) for k in range(C)} for s in range(4)},'rhythm_bars':{str(s):{NAMES[k]:len(v) for k,v in r.items()} for s,r in enumerate(R)},'loop_derived_articulations':{str(s):{NAMES[k]:int(derived[s,k]) for k in (1,2)} for s in range(4)}}
    json.dump(info,open(OUT/'pool_audit.json','w'),indent=2);print('pools',info,flush=True)
    return P,R
class Arranger:
    def __init__(self,P,R,seed):
        self.P=P;self.R=R;self.rng=np.random.default_rng(seed);self.queues={};self.used=collections.defaultdict(set);self.quality=collections.Counter()
    def pick(self,k):
        if not self.queues.get(k):self.queues[k]=list(self.rng.permutation(len(self.P[k])))
        i=self.queues[k].pop();self.used[k].add(int(i));return self.P[k][i]
    def make(self,i,focus=None):
        rng=self.rng;bpm=float(rng.uniform(122,132));beat=60/bpm*SR;n=round(4*beat);a=np.zeros((7,2,n),'f4');ref=[[] for _ in range(C)]
        avail=[k for k in range(C) if self.P[k]];anchor=avail[i%len(avail)] if focus is None else focus[0]
        others=[j for j in avail if j!=anchor];num=int(rng.choice([0,1,2,3,4,5],p=[.09,.12,.19,.28,.22,.1]));ks=[anchor]+list(rng.choice(others,min(len(others),num),replace=False))
        if focus is not None and focus[1] in avail and focus[1] not in ks:ks.append(focus[1])
        if i%4==0 and anchor!=0 and (focus is None or focus[1]!=0):ks=[k for k in ks if k!=0]
        if self.P[6] and rng.random()<.22:ks.append(6)
        timing={}
        for k in ks:
            if k in (0,3) and rng.random()<.85:
                hits=np.array([0,1,2,3] if k==0 else [1,3],float)
                if k==3 and rng.random()<.45:hits=np.sort(np.r_[hits,rng.choice(np.arange(16)/4,1)+.0])
                v=np.ones(len(hits));v[np.abs(hits-np.round(hits))>.12]=.32
            elif self.R[k] and rng.random()<.78:
                p=self.R[k][rng.integers(len(self.R[k]))];hits=p[:,0].copy();v=p[:,1].copy()
            else:
                slots=np.arange(0,32,4 if k==1 and i%2 else 2 if k in (1,2) else 1);size=min(len(slots),int(rng.integers(3,12)))
                hits=np.sort(rng.choice(slots,size,replace=False))/8;v=rng.uniform(.2,1,len(hits))
            timing[k]=(hits,v)
        if focus is not None and focus[1] in timing and focus[0] in timing:
            k,j=focus
            if j in (0,1,2,3) and k!=j:
                b,v=timing[k];other=timing[j][0]
                # challenge exact layering and short flams, not random uniform noise
                if len(b) and len(other):b[:min(2,len(b))]=other[:1]+rng.choice([0,.015,-.015,.035],size=min(2,len(b)))
        for k,(b,v) in timing.items():
            w=dsp(self.pick(k),rng,int(rng.integers(8)) if rng.random()<.68 else 0)
            gain=10**(rng.uniform(-14,1)/20)
            if focus is not None and k==focus[0]:gain*=rng.uniform(.28,.65)
            for bt,vel in zip(b,v):
                if rng.random()<.19 and k not in (0,3):w=dsp(self.pick(k),rng,int(rng.integers(8)))
                pos=int(np.clip(round(bt*beat+rng.normal(0,.0028)*SR),0,n-1));q=w*gain*float(vel)*rng.uniform(.83,1.15)
                l=min(n-pos,q.shape[-1]);a[k,:,pos:pos+l]+=q[:,:l]
                if q.shape[-1]>l:
                    tail=min(n,q.shape[-1]-l);a[k,:,:tail]+=q[:,l:l+tail]
                if k<C:ref[k].append(pos)
        for k in range(C):
            rr=[]
            for x in sorted(ref[k]):
                if not rr or x-rr[-1]>.012*SR:rr.append(x)
            ref[k]=rr
        mix=a.sum(0);peak=float(abs(mix).max())
        if not np.isfinite(a).all() or peak<1e-7:raise ValueError('invalid audio')
        # Shared headroom, preserves exact stem sum and stereo. Monitor mono
        # compatibility; don't discard legitimate negative-correlation cases.
        scale=.79/peak;a*=scale;mix=a.sum(0)
        if float(abs(mix).max())>.791:raise ValueError('clipping')
        e=float(np.sum(mix*mix));mono=float(np.sum(mix.mean(0)**2))*2/max(e,1e-15)
        self.quality['renders']+=1;self.quality['mono_risk']+=mono<.15
        return mix,a,ref,bpm
def features_and_labels(m,refs):
    x=frames(m);y=np.zeros((len(x),C),'f4')
    for k,rr in enumerate(refs):
        for pos in rr:
            t=pos/HOP;i=int(round(t))
            for w in range(max(0,i-2),min(len(y),i+3)):y[w,k]=max(y[w,k],np.exp(-.5*((w-t)/1.05)**2))
    return x,y
def mfeatures(m,a,refs,rng,num=44):
    loc=np.array([p for v in refs for p in v],int)
    p=np.r_[rng.integers(0,m.shape[-1],num//2),rng.choice(loc,num-num//2,replace=True)+rng.integers(-3000,3500,num-num//2)] if len(loc) else rng.integers(0,m.shape[-1],num)
    p=np.clip(p,0,m.shape[-1]-1)
    pad=np.pad(a,((0,0),(0,0),(L//2,L//2)))
    z=np.stack([pad[:,:,j:j+L] for j in p]);pow=targets(z);e=pow.sum(-1);y=pow/(e[:,:,None]+1e-12);w=np.sqrt(e);w/=w.sum(1,keepdims=True)+1e-12
    return feat(z.sum(1)),y,w
def build(P,R,s,num,seed,tag,focus=None,retain=False):
    arr=Arranger(P[s],R[s],seed);rng=arr.rng;xs=[];ys=[];mx=[];my=[];mw=[];truth=[];waves={};stems={};bpm=[];full=[]
    for i in range(num):
        f=None if focus is None else tuple(focus[i%len(focus)])
        m,a,r,b=arr.make(i,f);x,y=features_and_labels(m,r)
        if s==0:
            pos=np.flatnonzero(y.max(1)>.09);neg=np.flatnonzero(y.max(1)<=.09)
            ix=np.unique(np.r_[pos,rng.choice(neg,min(len(neg),max(100,len(pos)*2)),replace=False)])
            x=x[ix];y=y[ix]
        xs.append(x.astype('f2'));ys.append(y.astype('f2'));truth.append(r);bpm.append(b);full.append(len(x))
        xx,yy,ww=mfeatures(m,a,r,rng);mx.append(xx);my.append(yy);mw.append(ww)
        if retain:waves[str(i)]=m;stems[str(i)]=a[:6]
        if i%100==0:print('render',tag,i,'/',num,flush=True)
    np.savez(OUT/f'{tag}_onsets.npz',X=np.concatenate(xs),Y=np.concatenate(ys),lengths=full)
    np.savez(OUT/f'{tag}_masks.npz',X=np.concatenate(mx),Y=np.concatenate(my),W=np.concatenate(mw))
    if retain:np.savez(OUT/f'{tag}_waves.npz',**waves);np.savez(OUT/f'{tag}_stems.npz',**stems)
    json.dump({'refs':truth,'bpm':bpm},open(OUT/f'{tag}_truth.json','w'))
    return {'mixes':num,'frames':sum(full),'mask_windows':num*44,'quality':dict(arr.quality),'used':{NAMES[k]:len(v) for k,v in arr.used.items()}}
def main():
 P,R=pools();report={}
 # Fixed held-out arrangements prepared once before training. Legacy test
 # pools are diagnostic, not wholly novel real tracks; never used in selection.
 for s,n,seed,tag,keep in [(0,900,102001,'train',False),(1,100,102002,'cal',True),(3,100,102003,'test',True)]:
    if not (OUT/f'{tag}_onsets.npz').exists():report[tag]=build(P,R,s,n,seed,tag,retain=keep)
 json.dump(report,open(OUT/'arrangements.json','w'),indent=2)
if __name__=='__main__':main()
