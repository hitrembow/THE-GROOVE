"""Research 0.9.7: transfer from authentic isolated hand-drum performance bank.
All four source instrument folders map to the SAME family. Complete instrument
groups isolated (Conga+Djembe train, Rebolo validation, Akete test) to exclude
same-session/related-shot leakage. Old source partitions retained. Isolated
performance references are automated weak labels, not human annotations.
Audio and private inventory stay local; only weights and aggregate metrics export.
"""
import json,sys,collections,subprocess
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.special import expit
from handdrum096 import get_pools,frames,eval_scores,stats,match,peaks,HOP,FAMILY,SR
def normalize(x):
    return x/max(float(np.sqrt(np.mean(x*x))),1e-7)
def process(x,rng):
    # All processing is applied to an original recording, no synthetic drums.
    x=x.copy();effect=int(rng.integers(6))
    if effect==1:x=signal.sosfilt(signal.butter(2,rng.uniform(1000,13000),fs=SR,output='sos'),x,axis=-1)
    if effect==2:x=signal.sosfilt(signal.butter(2,rng.uniform(55,500),fs=SR,btype='highpass',output='sos'),x,axis=-1)
    if effect==3:x=np.tanh(x/max(abs(x).max(),1e-8)*rng.uniform(.8,2))
    if effect==4:
        k=int(rng.uniform(.028,.12)*SR)
        if k<x.shape[1]:x[:,k:]+=x[:,:-k]*rng.uniform(.12,.27)
    if effect==5:
        mid=x.mean(0);side=(x[0]-x[1])/2*rng.uniform(.45,1.3);x=np.stack([mid+side,mid-side])
    return normalize(x.astype(np.float32))
def prepare(base,out):
    old=base/'research096'; historical=out/'historical_pool';historical.mkdir(exist_ok=True);pools,_=get_pools(base,historical)
    rows=json.load(open(out/'private_inventory.json'));raw=np.load(out/'clean.npz')
    # Corroborate isolated-loop anchors with actual sample waveform matches;
    # never force a whole loop into the one-shot's label/timing.
    matched=0
    for shot in rows:
        hit=shot.get('waveform_match',{})
        if hit.get('correlation',0)<.93:continue
        r=rows[hit['loop']];t=int(hit['sample'])
        if r['class']!=shot['class']:continue
        nearby=[i for i,q in enumerate(r['ref']) if abs(q-t)<=.020*SR]
        if nearby:
            i=min(nearby,key=lambda i:abs(r['ref'][i]-t));r['conf'][i]=1.;matched+=1
    print('strong waveform-corroborated anchors',matched,flush=True)
    rng=np.random.default_rng(970124);split={'Conga':0,'Djembe':0,'Rebolo':1,'Akete':3}
    summary={}; shotbank=collections.defaultdict(list)
    for r in rows:
        if r['loop'] or r['duplicate_of'] is not None:continue
        # Full one-shots/fills are all used in native training or reserved
        # validation/test. For controlled mixtures take one authentic attack
        # snippet per source when at least 40ms uncontested by another onset
        # is available. Reference is clip placement, not a human loop annotation.
        if r['ref']:
            a=raw[str(r['id'])]
            env=np.max(abs(a),axis=0);q=np.flatnonzero(env>=.035*env.max())
            if not len(q):continue
            st=max(0,int(q[0])-int(.0015*SR))
            next_hits=[t for t in r['ref'] if t>st+int(.045*SR)]
            end=min(a.shape[1],st+int(.24*SR),min(next_hits)-int(.006*SR) if next_hits else a.shape[1])
            if end-st<int(.04*SR):continue
            x=a[:,st:end].copy()
            x/=max(float(np.sqrt(np.mean(x[:,:2205]**2))),1e-5)
            fade=min(220,x.shape[1]//4);x[:,-fade:]*=np.linspace(1,0,fade,dtype=np.float32)
            shotbank[split[r['class']]].append(x)
    for s in (0,1,3):
        P=pools[s];others=[k for k in P if k not in FAMILY];X=[];Y=[];W=[];G=[];truth=[];meta=[];wavebank={};cleanstems={}
        def pick(k):
            return P[k][rng.integers(len(P[k]))]
        def accompaniment(length,bpm):
            step=SR*60/bpm/4;z=np.zeros((2,length),np.float32)
            for i in range(int(np.ceil(length/step))):
                st=int(i*step)
                def insert(k,db,delta=0):
                    w=pick(k);pos=int(np.clip(st+delta,0,length-1));n=min(length-pos,w.shape[1]);z[:,pos:pos+n]+=w[:,:n]*10**(db/20)
                if i%4==0 and P.get('old9'):insert('old9',float(rng.uniform(-1,4)))
                if i%8==4:
                    k=rng.choice([z for z in ('clap','old4','snare','old5','layer') if P.get(z)] or others);insert(k,float(rng.uniform(-8,0)))
                if i%4==2:
                    k=next((k for k in ('open','old0','old2') if P.get(k)),None)
                    if k:insert(k,float(rng.uniform(-13,-3)))
                if rng.random()<.54:
                    insert(rng.choice(others),float(rng.uniform(-20,-4)),int(rng.uniform(-.01,.016)*SR))
            return z
        def add(a,ref,conf,kind,typ,bpm,target=None,weight=1):
            # Performance references uncertainty: don't treat unmatched flux
            # as exact ground truth; uncertain neighbours not strong negatives.
            a=(a/max(float(abs(a).max()),1.e-8)).astype(np.float32)
            x=frames(a);T=len(x);y=np.zeros(T,np.float32);ww=np.full(T,.19 if kind!='controlled' and kind!='negative' else 1.,np.float32)
            exact=kind in ('controlled','negative');positions=[]
            for t,c in zip(ref,conf):
                i=int(np.clip(round(t/HOP),0,T-1));positions.append(int(t))
                y[max(0,i-1):min(T,i+2)]=1.
                ww[max(0,i-1):min(T,i+2)]=1. if exact else max(.15,.55*c)
            if s==0:
                pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0)
                hard=np.zeros(T,bool)
                for t in ref:
                    i=int(round(t/HOP));hard[max(0,i-9):min(T,i+10)]=True
                hn=np.flatnonzero(hard&(y==0));nn=np.flatnonzero(~hard&(y==0))
                ids=np.r_[pos,rng.choice(hn,min(len(hn),max(120,len(pos)*2)),replace=False),rng.choice(nn,min(len(nn),max(160,len(pos)*2)),replace=False)]
                X.append(x[ids]);Y.append(y[ids]);W.append(ww[ids]*weight)
            else:
                j=len(truth);X.append(x);G.append(np.full(T,j,np.int32));truth.append(positions);meta.append({'weak':not exact,'kind':kind,'source_group':typ,'has_hand':bool(ref),'bpm':bpm})
                wavebank[str(j)]=a
            return len(positions)
        rr=[r for r in rows if split[r['class']]==s and r['duplicate_of'] is None]
        count=collections.Counter()
        for idx,r in enumerate(rr):
            if idx%40==0:print('building new recordings',s,idx,'/',len(rr),flush=True)
            a=raw[str(r['id'])];bpm=r['bpm'] or 128
            # Full performances including fills, no truncation at first attack.
            ref=r['ref'];conf=r['conf'];typ=r['class']
            # For scoring, reference events require generic detector or
            # acoustic consensus; flux-only label is used with weak weight.
            if s!=0:ref=[t for t,c in zip(ref,conf) if c>=.58];conf=[1.]*len(ref)
            count['recordings']+=1
            if s==0:
                for rep in range(2):
                    hand=normalize(a) if rep==0 else process(a,rng)
                    if rep==0 and rng.random()<.30:mix=hand
                    else:
                        other=accompaniment(a.shape[1],bpm)
                        mix=hand*10**(rng.uniform(-13,4)/20)+normalize(other)
                    count['native_training_ref']+=add(mix,ref,conf,'native_training',typ,bpm,weight=1.15)
            else:
                add(a,ref,conf,'isolated_proxy',typ,bpm)
                hand=normalize(a)*10**(rng.uniform(-12,1)/20);other=normalize(accompaniment(a.shape[1],bpm))
                add(hand+other,ref,conf,'mixed_proxy',typ,bpm)
        # Controlled known placements from actual short shots. Not called
        # original loops; exact reference is insertion position near attack.
        for j in range({0:100,1:24,3:32}[s]):
            bpm=float(rng.uniform(124,130));step=SR*60/bpm/4;length=int(32*step);mix=accompaniment(length,bpm);ref=[]
            source=shotbank[s]
            # Genuine isolated source groups only. No fallback to test audio.
            if not source:break
            if j%8!=0:
                for i in range(32):
                    if rng.random()<.50:
                        st=int(np.clip((i+rng.uniform(-.15,.22))*step,0,length-64));w=source[rng.integers(len(source))]
                        if rng.random()<.40:
                            w=process(w,rng)*.4
                        n=min(length-st,w.shape[1]);mix[:,st:st+n]+=w[:,:n]*10**(rng.uniform(-20,1)/20);ref.append(st)
                        if rng.random()<.18:
                            st=min(length-64,st+int(rng.uniform(.022,.055)*SR));w=source[rng.integers(len(source))];n=min(length-st,w.shape[1]);mix[:,st:st+n]+=w[:,:n]*10**(rng.uniform(-23,-5)/20);ref.append(st)
            ref=sorted(ref);ref=[t for i,t in enumerate(ref) if i==0 or t-ref[i-1]>=.017*SR]
            count['controlled_ref']+=add(mix,ref,[1.]*len(ref),'controlled' if ref else 'negative','new short shot group',bpm,weight=1.)
        if s==0:np.savez(out/'train.npz',X=np.concatenate(X),Y=np.concatenate(Y),W=np.concatenate(W))
        else:
            np.savez(out/f'data{s}.npz',X=np.concatenate(X),group=np.concatenate(G));np.savez(out/f'waves{s}.npz',**wavebank);json.dump({'truth':truth,'meta':meta},open(out/f'truth{s}.json','w'))
        summary[s]={**count,'eligible_short_shots':len(shotbank[s]),'frames':sum(len(v) for v in X)}
        print('new dataset',s,summary[s],flush=True)
    json.dump(summary,open(out/'dataset.json','w'),indent=2)
def train(base,out):
    old=base/'research096';m=np.load(old/'model_final.npz');mu=m['mean'];sd=m['scale']
    rng=np.random.default_rng(97117)
    W=[m[f'w{i}'].copy() for i in range(1,4)];b=[m[f'b{i}'].copy() for i in range(1,4)]
    pars=W+b;mm=[np.zeros_like(p) for p in pars];vv=[np.zeros_like(p) for p in pars];step=0
    def predict(x):return expit((np.maximum(0,np.maximum(0,x@W[0]+b[0])@W[1]+b[1])@W[2]+b[2]).ravel())
    # Old exact replay + native replay keeps original conga/bongo competence.
    # Hard negatives high-scoring under previous model selected TRAIN only.
    arrays=[]
    for path in [old/'train.npz',old/'native_train.npz',out/'train.npz']:
        d=np.load(path);x=np.clip((d['X']-mu)/sd,-20,20);y=d['Y'];sw=d['W'];p=predict(x)
        if path.parent==old:
            ids=rng.choice(len(y),min(len(y),105000 if path.name=='train.npz' else 65000),replace=False)
            weight=sw[ids].copy()
            if path.name=='train.npz':weight*=np.where((y[ids]==0)&(sw[ids]>=.99)&(p[ids]>.5),1.6,1)
        else:
            ids=rng.choice(len(y),min(len(y),140000),replace=False);weight=sw[ids]
        arrays.append((x[ids],y[ids],weight));del x,y,sw,d,p
    X=np.concatenate([a[0] for a in arrays]);Y=np.concatenate([a[1] for a in arrays]);sw=np.concatenate([a[2] for a in arrays]);del arrays
    print('training sampled frames',len(X),int(Y.sum()),flush=True)
    def load(p,prefix='',s=1):
        d=np.load(p/f'{prefix}data{s}.npz');g=json.load(open(p/f'{prefix}truth{s}.json'));return np.clip((d['X']-mu)/sd,-20,20),d['group'],g
    V=[load(old),load(old,'native_'),load(out)]
    C=[load(old,s=2),load(old,'native_',2)]
    def score_set(items,probs,t,gap):
        res=[]
        for (x,groups,g),p in zip(items,probs):
            res.append(eval_scores(p,groups,g['truth'],g['meta'],t,gap))
        return res
    def select(items,include_new):
        probs=[predict(x) for x,g,m in items]
        results=[]
        for t in [.5,.55,.6,.65,.7,.75,.80,.85,.9]:
            for gap in (3,4):
                res=score_set(items,probs,t,gap)
                obj=.60*res[0]['controlled']['f1']+.40*res[1]['native_proxy']['f1'] if not include_new else .45*res[0]['controlled']['f1']+.20*res[1]['native_proxy']['f1']+.20*res[2]['native_proxy']['f1']+.15*res[2]['controlled']['f1']
                results.append((obj,t,gap,res))
        return max(results,key=lambda z:z[0])
    fixed=score_set(V,[predict(x) for x,g,j in V],float(m['threshold']),int(m['gap']))
    best_eval=select(V,True);base_eval=best_eval
    best=(best_eval[0],0,[p.copy() for p in pars],best_eval)
    print('base validation fixed',json.dumps(fixed),flush=True);print('baseline calibrated candidate',best_eval,flush=True)
    for ep in range(10):
        order=rng.permutation(len(X))
        for st in range(0,len(X),768):
            ids=order[st:st+768];x=X[ids];y=Y[ids];h0=x@W[0]+b[0];d1=(rng.random(h0.shape)>.10).astype(np.float32)/.90;h=np.maximum(h0,0)*d1
            z0=h@W[1]+b[1];d2=(rng.random(z0.shape)>.08).astype(np.float32)/.92;z=np.maximum(z0,0)*d2
            p=expit((z@W[2]+b[2]).ravel());delta=((p-y)*np.where(y>0,1.5,1)*sw[ids]/len(ids)).astype(np.float32)[:,None]
            dz=(delta@W[2].T)*(z0>0)*d2;dh=(dz@W[1].T)*(h0>0)*d1
            grads=[x.T@dh+.00008*W[0],h.T@dz+.00008*W[1],z.T@delta+.00008*W[2],dh.sum(0),dz.sum(0),delta.sum(0)]
            step+=1;lr=.00029*(1-.055*ep)
            for i,(par,g) in enumerate(zip(pars,grads)):
                mm[i]=.9*mm[i]+.1*g;vv[i]=.999*vv[i]+.001*g*g;par-=lr*mm[i]/(1-.9**step)/(np.sqrt(vv[i]/(1-.999**step))+1.e-7)
        e=select(V,True);print('epoch',ep+1,'score',round(e[0],4),'threshold',e[1],'gap',e[2],'old exact',round(e[3][0]['controlled']['f1'],4),'old proxy',round(e[3][1]['native_proxy']['f1'],4),'new proxy',round(e[3][2]['native_proxy']['f1'],4),'new exact',round(e[3][2]['controlled']['f1'],4),flush=True)
        if e[0]>best[0]:best=(e[0],ep+1,[p.copy() for p in pars],e)
        elif ep+1-best[1]>=4:break
    for p,q in zip(pars,best[2]):p[:]=q
    # Threshold/gap independently chosen on old calibration, combined with
    # Rebolo validation as domain-adaptation criterion (not test).
    cal=select(C+[V[2]],True);_,t,gap,res=cal
    np.savez(out/'model_final.npz',mean=mu,scale=sd,w1=W[0],w2=W[1],w3=W[2],b1=b[0],b2=b[1],b3=b[2],threshold=np.float32(t),gap=np.int32(gap))
    json.dump({'epoch':best[1],'sampled_train_frames':len(X),'baseline_validation':fixed,'baseline_best_validation':base_eval,'candidate_validation':best[3],'calibration_old_and_new_validation':cal,'test_used_for_selection':False},open(out/'selection.json','w'),indent=2)
    print('selected',best[1],best[0],t,gap,flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=base/'research097'
    if not (out/'data3.npz').exists():prepare(base,out)
    if '--build-only' not in sys.argv:train(base,out)
