"""Research 0.9.8: kick-absence gate on confirmed real top loops.
Only authenticated real drum recordings and DSP/placement augmentation. House
pack entirely held out. 909 device withheld from this gate (older models may
have seen it). Source WAVs and private row names never leave local workspace.
"""
import json,sys,zipfile,collections,io,hashlib,re,warnings
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.special import expit
from handdrum096 import frames,peaks,match,stats,HOP,SR,get_pools
warnings.filterwarnings('ignore',category=wavfile.WavFileWarning)
def audit(base,out):
    data={};rows=[];seen={}
    files=[('Tech House','Tech House Top Loops (The groove).zip'),('House','House Top Loops (the groove).zip')]
    for style,file in files:
        with zipfile.ZipFile(base/'upload'/file) as z:
            for name in sorted(z.namelist()):
                if not name.lower().endswith('.wav') or name.startswith('__MACOSX/'):continue
                sr,pcm=wavfile.read(io.BytesIO(z.read(name)));x=pcm.astype(np.float32);x=x[:,None] if x.ndim==1 else x;x=x[:,:2].T;x/=max(abs(x).max(),1e-8)
                if len(x)==1:x=np.repeat(x,2,axis=0)
                if sr!=SR:x=signal.resample_poly(x,SR//np.gcd(sr,SR),sr//np.gcd(sr,SR),axis=-1).astype('f4')
                key=hashlib.sha256(np.round(x*32767).astype('<i2').tobytes()).hexdigest();id=len(rows);dup=seen.get(key);seen.setdefault(key,id)
                f,pw=signal.welch(x,fs=SR,nperseg=4096,axis=-1);pwr=pw.mean(0);total=max(pwr.sum(),1e-18)
                num=int(re.search(r'(\d+)\.wav$',name).group(1));s=3 if style=='House' else (1 if num>40 else 0)
                if abs(len(x[0])/SR-7.5)>.005:s=-1
                rows.append(dict(id=id,style=style,name=name,sha=key,duplicate_of=dup,source_rate=int(sr),source_channels=1 if pcm.ndim==1 else pcm.shape[1],samples=int(x.shape[1]),duration=len(x[0])/SR,low_ratio=float(pwr[f<160].sum()/total),split=s))
                data[str(id)]=x.astype('f4')
    assert all(r['duplicate_of'] is None for r in rows),'split duplicates before training'
    json.dump(rows,open(out/'private_inventory.json','w'));np.savez(out/'top_waves.npz',**data)
def norm(x,ms=80):
    return x/max(float(np.sqrt(np.mean(x[:,:min(x.shape[1],int(SR*ms/1000))]**2))),1e-6)
def transform(x,rng,kind):
    x=x.copy()
    if kind==1:x=signal.sosfilt(signal.butter(2,rng.uniform(100,1600),fs=SR,output='sos'),x,axis=-1)
    elif kind==2:x=signal.sosfilt(signal.butter(2,rng.uniform(33,155),btype='highpass',fs=SR,output='sos'),x,axis=-1)
    elif kind==3:x=np.tanh(x/max(abs(x).max(),1e-6)*rng.uniform(.8,2.1))
    elif kind==4:
        t=np.arange(x.shape[1])*rng.uniform(.85,1.15);x=np.stack([np.interp(t,np.arange(x.shape[1]),a,right=0) for a in x])
    return norm(x.astype('f4'))
def prepare(base,out):
    if not (out/'top_waves.npz').exists():audit(base,out)
    rows=json.load(open(out/'private_inventory.json'));waves=np.load(out/'top_waves.npz')
    # 7.368 s truncated file explicitly quarantined, audio not repaired or
    # treated as complete four-bar recording.
    for r in rows:
        if abs(r['duration']-7.5)>.005:r['split']=-1
    old=out/'historical_pool';old.mkdir(exist_ok=True);pools,_=get_pools(base,old)
    rng=np.random.default_rng(98201)
    kick808=pools[0]['old9'];kick909=pools[3]['old9']
    # Previous pool audit reserves the entire 909 source. 808 calibration uses
    # disjoint recordings of the same device, not independent manufacturer.
    perm=rng.permutation(len(kick808));kicks={0:[kick808[i] for i in perm[:-10]],1:[kick808[i] for i in perm[-10:]],3:kick909}
    print('kick sources', {str(k):len(v) for k,v in kicks.items()},flush=True)
    summary={}
    for s in (0,1,3):
        X=[];Y=[];W=[];G=[];truth=[];meta=[];raw={};srcs={};residual={};use=set()
        P=pools[s];others=[k for k in ('old6','old7','old10') if P.get(k)]
        rr=[r for r in rows if r['split']==s];order=list(rng.permutation(len(kicks[s])))
        def shot():
            if not order:order.extend(rng.permutation(len(kicks[s])))
            i=order.pop();use.add(int(i));return kicks[s][i]
        def add(a,k,typ,ref,r):
            # exact linear mix of known top (possibly processed or extra
            # hand-drum/tom audio) with authentic kick audio.
            m=a+k;gain=max(float(abs(m).max()),1.e-8);m=(m/gain).astype('f4');a=(a/gain).astype('f4');k=(k/gain).astype('f4')
            x=frames(m);y=np.zeros(len(x),np.float32)
            ix=np.clip(np.round(np.array(ref,dtype=float)/HOP).astype(int),0,len(x)-1)
            for i in ix:y[max(0,i-1):min(len(y),i+2)]=1
            if s==0:
                pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0);hard=np.zeros(len(y),bool)
                for i in ix:hard[max(0,i-12):min(len(y),i+20)]=True
                hn=np.flatnonzero(hard&(y==0));other=np.flatnonzero(~hard&(y==0))
                # Low-band hard negatives are real tails and tom/conga attacks.
                low=x[:,3*66+33:3*66+36].max(1)
                hardlow=neg[np.argsort(-low[neg])[:min(len(neg),120)]]
                ids=np.unique(np.r_[pos,rng.choice(hn,min(len(hn),max(100,len(pos)*4)),replace=False),rng.choice(other,min(len(other),220),replace=False),hardlow]).astype(int)
                X.append(x[ids]);Y.append(y[ids]);W.append(np.where(y[ids]>0,2.5,1.).astype('f4'))
            else:
                j=len(truth);X.append(x);G.append(np.full(len(x),j,np.int32));truth.append(ref);meta.append({'kind':typ,'recording':r['id'],'bpm':128,'kick_present':bool(ref)})
                # For compiled end-to-end testing retain PCM and exact matched components locally.
                raw[str(j)]=m;srcs[str(j)]=k;residual[str(j)]=a
        for ri,r in enumerate(rr):
            x=waves[str(r['id'])];x=x/max(float(np.sqrt(np.mean(x*x))),1e-5);n=x.shape[1];zero=np.zeros_like(x);beat=SR*60/128
            add(x,zero,'real_top_no_kick',[],r)
            # Extra hard-negative examples: actual Conga/Bongo/Tom recordings,
            # boost relative low-end without any kick. No audio invented.
            if s!=3 or ri%3==0:
                y=x.copy()
                for b in range(0,16,2):
                    if others:
                        a=P[rng.choice(others)];w=a[rng.integers(len(a))]
                        st=min(n-1,int((b+.0)*beat));l=min(w.shape[1],n-st);y[:,st:st+l]+=w[:,:l]*10**(rng.uniform(-5,5)/20)
                add(y,zero,'hard_negative_handdrums_toms',[],r)
            # Training covers quiet, saturated, filtered, loud, repeated and
            # isolated/sparse real kicks. Test uses separate source device.
            for j in range(3 if s==0 else 2):
                typ='full_drums_regular' if j==0 else 'full_drums_sparse_processed' if j==1 else 'full_drums_filtered_regular'
                bts=np.arange(16) if j!=1 else np.sort(rng.choice(np.arange(16),int(rng.integers(1,5)),replace=False))
                k=np.zeros_like(x);ref=[]
                w=shot();effect=int(rng.integers(5)) if j==1 else (0 if j==0 else int(rng.integers(1,5)));w=transform(w,rng,effect)
                db=float(rng.uniform(-3,12)) if j==0 else float(rng.uniform(-11,7))
                for b in bts:
                    # Small native offsets; no dependence on quantized grid.
                    st=int(np.clip(round(b*beat+rng.uniform(-.009,.009)*SR),0,n-64));l=min(w.shape[1],n-st)
                    k[:,st:st+l]+=w[:,:l]*10**((db+rng.uniform(-1.5,1.5))/20);ref.append(st)
                add(x,k,typ,sorted(ref),r)
            if (ri+1)%10==0:print('prepared',s,ri+1,'/',len(rr),flush=True)
        if s==0:np.savez(out/'train.npz',X=np.concatenate(X),Y=np.concatenate(Y),W=np.concatenate(W))
        else:
            np.savez(out/f'data{s}.npz',X=np.concatenate(X),group=np.concatenate(G));np.savez(out/f'waves{s}.npz',**raw);np.savez(out/f'kick{s}.npz',**srcs);np.savez(out/f'other{s}.npz',**residual)
            json.dump({'truth':truth,'meta':meta},open(out/f'truth{s}.json','w'))
        summary[s]={'original_loops':len(rr),'kick_sources':len(kicks[s]),'kick_sources_used':len(use),'frames':sum(len(v) for v in X),'mixtures':len(X),'test_cases':dict(collections.Counter(m['kind'] for m in meta))}
    json.dump(summary,open(out/'dataset.json','w'),indent=2);print('data summary',summary,flush=True)
def score(p,grp,g,t,hi):
    tp=fp=fn=0;pos=neg=0;rec=fa=0;et=np.zeros(3,np.int64);gate_tp=gate_fp=0
    for i,(ref,m) in enumerate(zip(g['truth'],g['meta'])):
        q=p[grp==i];h=peaks(q,t,12);strong=bool(len(q) and q.max()>=hi);admit=strong or len(h)>=2
        if ref:pos+=1;rec+=admit
        else:neg+=1;fa+=admit
        if admit:
            v,_=match(h,ref);et+=v
        else:et[2]+=len(ref)
    return dict(pos=pos,neg=neg,admitted_positive=int(rec),admitted_negative=int(fa),loop_recall=rec/max(1,pos),loop_false_positive_rate=fa/max(1,neg),event=stats(et))
def train(out):
    A=np.load(out/'train.npz');x=A['X'];y=A['Y'];sw=A['W'];mu=x.mean(0);sd=np.maximum(x.std(0),.15);x=np.clip((x-mu)/sd,-20,20)
    V=np.load(out/'data1.npz');vx=np.clip((V['X']-mu)/sd,-20,20);vg=V['group'];g=json.load(open(out/'truth1.json'))
    rng=np.random.default_rng(98311);D=x.shape[1]
    W=[(rng.standard_normal((a,b))*np.sqrt(2/a)).astype('f4') for a,b in [(D,96),(96,48),(48,1)]];b=[np.zeros(z,'f4') for z in [96,48,1]]
    pars=W+b;mm=[np.zeros_like(p) for p in pars];vv=[np.zeros_like(p) for p in pars];step=0;best=None
    def select():
        p=expit((np.maximum(0,np.maximum(0,vx@W[0]+b[0])@W[1]+b[1])@W[2]+b[2]).ravel());scores=[]
        for t in [.45,.55,.65,.75,.85,.9,.95]:
            for hi in [max(.75,t),max(.85,t),max(.93,t),.98,.995]:
                r=score(p,vg,g,t,hi)
                # Penalize kick on absent audio strongly, but don't select a
                # trivial all-negative model; retain positives and timing.
                obj=.65*r['loop_recall']+.35*r['event']['f1']-1.10*r['loop_false_positive_rate']
                scores.append((obj,t,hi,r))
        return max(scores,key=lambda a:a[0])
    for ep in range(18):
        order=rng.permutation(len(x))
        for st in range(0,len(x),768):
            ids=order[st:st+768];xx=x[ids];yy=y[ids];h0=xx@W[0]+b[0];d1=(rng.random(h0.shape)>.13).astype('f4')/.87;h=np.maximum(0,h0)*d1
            z0=h@W[1]+b[1];d2=(rng.random(z0.shape)>.1).astype('f4')/.9;z=np.maximum(0,z0)*d2
            p=expit((z@W[2]+b[2]).ravel());delta=((p-yy)*sw[ids]/len(ids)).astype('f4')[:,None]
            dz=(delta@W[2].T)*(z0>0)*d2;dh=(dz@W[1].T)*(h0>0)*d1
            grad=[xx.T@dh+.0001*W[0],h.T@dz+.0001*W[1],z.T@delta+.0001*W[2],dh.sum(0),dz.sum(0),delta.sum(0)]
            step+=1;lr=.001*(.4+.6*np.cos(np.pi*ep/36))
            for i,(par,d) in enumerate(zip(pars,grad)):
                mm[i]=.9*mm[i]+.1*d;vv[i]=.999*vv[i]+.001*d*d;par-=lr*mm[i]/(1-.9**step)/(np.sqrt(vv[i]/(1-.999**step))+1.e-7)
        e=select();print('epoch',ep+1,'objective',round(e[0],4),'threshold',e[1],e[2],'validation',e[3],flush=True)
        if best is None or e[0]>best[0]:best=(e[0],ep+1,[q.copy() for q in pars],e)
        elif ep+1-best[1]>=5:break
    for a,c in zip(pars,best[2]):a[:]=c
    _,t,hi,r=best[3]
    np.savez(out/'model_final.npz',mean=mu,scale=sd,w1=W[0],w2=W[1],w3=W[2],b1=b[0],b2=b[1],b3=b[2],threshold=np.float32(t),strong=np.float32(hi),gap=np.int32(12))
    json.dump({'selected_epoch':best[1],'selection_score':best[0],'threshold':t,'strong':hi,'validation':r,'train_frames':len(y),'train_positive_frames':int(y.sum()),'test_used_for_selection':False},open(out/'selection.json','w'),indent=2)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=base/'research098';out.mkdir(exist_ok=True)
    if not (out/'data3.npz').exists():prepare(base,out)
    if '--build-only' not in sys.argv:train(out)
