"""Family-only onset model. Authentic user recordings exclusively.
Separate recording-group train/validation/calibration/test; weak isolated-loop
reference is separately scored, never claimed annotated ground truth. No audio
or private source identities exported. Entire subgroup partitions from 0.9.5 retained.
"""
import json,sys,collections,zipfile,subprocess
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.special import expit
from scipy.optimize import linear_sum_assignment
from recognition093 import read,stream_detect,SR
HOP=220;CTX=(-5,-3,-1,0,1,2,4,7);B=32;D=2*(B+1)*len(CTX)
FAMILY={'old6','old7'}
def frames(w):
    # Shared frontend: normalized stereo power, not mono summation. Independent
    # low/mid resolution and attack resolution, without temporal quantization.
    n=w.shape[1];T=(n+HOP-1)//HOP+1;peak=max(float(abs(w).max()),1.e-8);w=w/peak;parts=[]
    for N in (512,2048):
        x=np.pad(w,((0,0),(N//2,N//2+HOP)))
        a=np.lib.stride_tricks.sliding_window_view(x,N,axis=1)[:,::HOP,:][:,:T]
        p=(abs(fft.rfft(a*np.hanning(N).astype(np.float32),axis=-1))**2).mean(0)/(N*N)
        hz=np.arange(N//2+1)*SR/N
        bm=np.where(hz<1400,np.minimum(15,(hz/1400*16).astype(int)),16+np.clip((16*np.log(np.maximum(1400,hz)/1400)/np.log(22050/1400)).astype(int),0,15))
        f=p@np.eye(B,dtype=np.float32)[bm]
        parts.append(np.log10(np.maximum(np.c_[f,p.sum(1)],1e-12)))
    raw=np.concatenate(parts,axis=1).astype(np.float32)
    return np.concatenate([raw[np.clip(np.arange(T)+d,0,T-1)] for d in CTX],axis=1)
def match(pred,truth,tol=.020*SR):
    # Ordered one-to-one matching (max number of pairs within tolerance).
    a=sorted(int(v) for v in pred);b=sorted(int(v) for v in truth);i=j=tp=0;errs=[]
    while i<len(a) and j<len(b):
        if a[i]<b[j]-tol:i+=1
        elif b[j]<a[i]-tol:j+=1
        else:tp+=1;errs.append(abs(a[i]-b[j])*1000/SR);i+=1;j+=1
    return (tp,len(a)-tp,len(b)-tp),errs
def stats(v,errors=[]):
    tp,fp,fn=map(int,v);return {'f1':2*tp/max(1,2*tp+fp+fn),'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'tp':tp,'fp':fp,'fn':fn,'median_matched_error_ms':float(np.median(errors)) if len(errors) else None}
def peaks(p,threshold,gap=4):
    # Pick strongest local peaks then suppress only nearby duplicate outputs.
    q=np.flatnonzero((p>=threshold)&(p>=np.r_[-1,p[:-1]])&(p>np.r_[p[1:],-1]))
    keep=[]
    for i in q[np.argsort(-p[q],kind='stable')]:
        if all(abs(int(i)-j)>=gap for j in keep):keep.append(int(i))
    return np.array(sorted(keep),dtype=np.int32)*HOP
def get_pools(base,out):
    pools=[collections.defaultdict(list) for _ in range(4)];lo=[[] for _ in range(4)];zs={};counts=collections.Counter()
    allrows=[]
    for folder,name in [('research095','private_split.json'),('research094','private_new_split.json'),('research093','private_split.json')]:
        for r in json.load(open(base/folder/name)):
            k='old'+str(r['cat']) if 'cat' in r else r['kind'];s=int(r['split'])
            if folder=='research095':isloop=False
            elif folder=='research094':isloop=r['loop']
            else:isloop=r['seconds']>=.85 and not r['pack'].startswith(('808','909'))
            if k in ('hybrid','ride'):continue
            # One complete 909 kick device family reserved for new dense model;
            # previous recognizers may have trained on it. No use in new train.
            if k=='old9' and r.get('pack','').startswith('909'):s=3
            if isloop and k not in FAMILY:continue
            allrows.append((s,k,isloop,r))
    # Keep any normalized PCM duplicate entirely in its highest partition.
    latest={}
    for s,k,isloop,r in allrows:latest[r['key']]=max(s,latest.get(r['key'],0))
    seen=set()
    for s,k,isloop,r in allrows:
        key=r['key']
        if key in seen:continue
        seen.add(key);s=latest[key]
        path=r['path']
        if path not in zs:zs[path]=zipfile.ZipFile(path)
        a=read(zs[path],r['name'])
        if not len(a[0]) or abs(a).max()<1e-8:continue
        if isloop:
            # Named hand-drum loop: useful for native rhythm, only weak labels.
            if len(a[0])>=int(.5*SR):lo[s].append((a[:,:min(a.shape[1],int(8*SR))],k))
            continue
        envelope=np.max(abs(a),axis=0);q=np.flatnonzero(envelope>=.035*envelope.max())
        if not len(q):continue
        st=max(0,int(q[0])-int(.0015*SR));x=a[:,st:st+int(.70*SR)].copy()
        if x.shape[1]<64:continue
        # Normalize by first 50ms RMS; identical gain on both channels.
        x/=max(float(np.sqrt(np.mean(x[:,:2205]**2))),1e-5)
        if x.shape[1]>=80:x[:,-80:]*=np.linspace(1,0,80,dtype=np.float32)
        pools[s][k].append(x);counts[s,k]+=1
    for z in zs.values():z.close()
    audit={'source_counts_by_split':{str(s):{k:int(v) for (a,k),v in counts.items() if a==s} for s in range(4)},'named_native_hand_loops_by_split':[len(x) for x in lo],'note':'095 subgroup holdout retained; 909 kick held out from new model only; weak loop reference, not ground truth. Duplicate WAV PCM groups not replicated.'}
    json.dump(audit,open(out/'audit.json','w'),indent=2);print('audited',json.dumps(audit),flush=True)
    return pools,lo
def prepare(base,out):
    pools,loops=get_pools(base,out);rng=np.random.default_rng(960120);proxy=subprocess.Popen([str(base/'research095/groove_cli095')],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    # Effects act only on authentic audio. For known-onset experiments, do not
    # introduce leading algorithmic delay; echoes are not labelled as new hit.
    h=[]
    for _ in range(12):
        rt=rng.uniform(.18,1.3);t=np.arange(int(.28*SR))/SR
        ir=rng.normal(size=len(t))*np.exp(-t*6.9/rt);ir=signal.sosfilt(signal.butter(1,rng.uniform(3500,12000),fs=SR,output='sos'),ir).astype(np.float32);ir/=max(np.linalg.norm(ir),1e-8);h.append(ir)
    def process(x,effect):
        if effect==0:return x
        x=x.copy()
        if effect==1:x=signal.sosfilt(signal.butter(2,rng.uniform(950,13000),fs=SR,output='sos'),x,axis=-1)
        elif effect==2:x=signal.sosfilt(signal.butter(2,rng.uniform(65,950),fs=SR,btype='highpass',output='sos'),x,axis=-1)
        elif effect==3:x=np.tanh(x*rng.uniform(.45,2))
        elif effect==4:
            wet=rng.uniform(.08,.38);x=(1-wet)*x+wet*signal.fftconvolve(x,h[rng.integers(len(h))][None],axes=-1)[:,:x.shape[1]]
        elif effect==5:
            t=int(rng.uniform(.025,.11)*SR)
            if t<x.shape[1]:x[:,t:]+=x[:,:-t]*rng.uniform(.10,.30)
        elif effect==6:
            t=np.arange(x.shape[1])*rng.uniform(.88,1.13);x=np.stack([np.interp(t,np.arange(x.shape[1]),a,right=0) for a in x])
        elif effect==7:
            mid=x.mean(0);side=(x[0]-x[1])/2*rng.uniform(.25,1.4);x=np.stack([mid+side,mid-side])
        return (x/max(float(np.sqrt(np.mean(x[:,:2205]**2))),1e-5)).astype(np.float32)
    for s,nloops in enumerate([360,48,48,80]):
        P=pools[s];keys=list(P);target=[k for k in FAMILY if P.get(k)];other=[k for k in keys if k not in FAMILY]
        # Cycle all recordings without replacement before sampling again.
        order={k:list(rng.permutation(len(v))) for k,v in P.items()};used=collections.defaultdict(set)
        def pick(k):
            if not order[k]:order[k]=list(rng.permutation(len(P[k])))
            i=order[k].pop();used[k].add(i);return P[k][i]
        trainX=[];trainY=[];trainW=[];valXs=[];valYs=[];valGroups=[];valWaves={};truths=[];meta=[]
        # More native same-family loops in training, separately tracked as weak.
        nweak=[75,12,12,20][s]
        for j in range(nloops+nweak):
            weak=j>=nloops;has_hand=weak or (rng.random()>.15)
            bpm=float(rng.uniform(120,134));step=SR*60/bpm/4;length=int(step*32);wave=np.zeros((2,length),np.float32);truth=[];events=[]
            def insert(k,st,db,effect):
                if not P.get(k):return
                st=int(np.clip(st,0,length-64));w=process(pick(k),effect);n=min(w.shape[1],length-st)
                wave[:,st:st+n]+=w[:,:n]*10**(db/20)
                # Same-family exact overlaps become one group, not two labels.
                events.append((st,k))
                if k in FAMILY:truth.append(st)
            if weak:
                src,k=loops[s][j%len(loops[s])];length=min(length,src.shape[1]);wave=src[:,:length].copy();wave/=max(float(np.sqrt(np.mean(wave**2))),1e-5);wave*=float(rng.uniform(.45,1.0))
                # Proxy onsets of isolated source. Not professional annotations.
                truth=list(stream_detect(proxy,wave))
                if not len(truth):weak=False
            # Diverse regular, syncopated and clustered arrangements using ONLY
            # source WAVs. The separate native-loop trials retain recorded rhythm.
            for i in range(32):
                st=int(i*step)
                if st>=length-64:break
                e=int(rng.integers(8)) if rng.random()<.57 else 0
                if i%4==0 and rng.random()<.65 and P.get('old9'):insert('old9',st,1,e)
                if i%4==2:
                    k=next((k for k in ('open','old0','old2') if P.get(k)),None)
                    if k and rng.random()<.75:insert(k,st,float(rng.uniform(-12,-2)),e)
                if i%8==4:
                    k=rng.choice([z for z in ('clap','old4','snare','old5','layer') if P.get(z)] or other);insert(k,st,float(rng.uniform(-10,1)),e)
                if rng.random()<.32:
                    k=rng.choice(other);insert(k,st+int(rng.uniform(-.009,.012)*SR),float(rng.uniform(-21,-3)),e)
                if has_hand and not weak and rng.random()<.48:
                    k=rng.choice(target);pos=st+int(rng.uniform(-.018,.034)*SR)
                    if rng.random()<.35:pos=st
                    db=float(rng.uniform(-23,1));insert(k,pos,db,int(rng.integers(8)) if rng.random()<.65 else 0)
                    if rng.random()<.20:insert(rng.choice(target),pos+int(rng.uniform(.023,.055)*SR),db-rng.uniform(1,8),int(rng.integers(8)))
                    if rng.random()<.12:insert(rng.choice(target),pos,db-rng.uniform(3,10),0)
            wave/=max(float(abs(wave).max()),1.e-8)
            truth=sorted(int(v) for v in truth if 0<=v<length)
            grouped=[]
            for v in truth:
                if not grouped or v-grouped[-1]>=int(.017*SR):grouped.append(v)
            X=frames(wave);T=len(X);Y=np.zeros(T,np.float32)
            ix=np.clip(np.round(np.array(grouped,dtype=float)/HOP).astype(int),0,T-1)
            for i in ix:Y[max(0,i-1):min(T,i+2)]=1
            if s==0:
                # All positives and nearby hard negatives; sample additional
                # negatives, including nontarget attacks and empty regions.
                positives=np.flatnonzero(Y>0);hard=np.zeros(T,bool)
                for i in ix:hard[max(0,i-8):min(T,i+9)]=True
                for st,k in events:
                    i=int(round(st/HOP));hard[max(0,i-2):min(T,i+3)]=True
                hard_ids=np.flatnonzero(hard&(Y==0));other_ids=np.flatnonzero(~hard&(Y==0))
                ids=np.r_[positives,rng.choice(hard_ids,min(len(hard_ids),max(100,len(positives)*3)),replace=False),rng.choice(other_ids,min(len(other_ids),90),replace=False)].astype(int)
                trainX.append(X[ids]);trainY.append(Y[ids]);trainW.append(np.full(len(ids),.32 if weak else 1,np.float32))
            else:
                valXs.append(X);valYs.append(Y);valGroups.append(np.full(T,j,np.int32));valWaves[str(j)]=wave;truths.append(grouped);meta.append({'weak':bool(weak),'n':len(grouped),'has_hand':bool(has_hand),'bpm':bpm})
            if (j+1)%80==0:print('prepared split',s,j+1,'/',nloops+nweak,flush=True)
        print('source usage',s,{k:[len(v),len(P[k])] for k,v in used.items()},flush=True)
        if s==0:np.savez(out/'train.npz',X=np.concatenate(trainX),Y=np.concatenate(trainY),W=np.concatenate(trainW))
        else:
            np.savez(out/f'data{s}.npz',X=np.concatenate(valXs),Y=np.concatenate(valYs),group=np.concatenate(valGroups));np.savez(out/f'waves{s}.npz',**valWaves)
            json.dump({'truth':truths,'meta':meta},open(out/f'truth{s}.json','w'))
        json.dump({k:[len(v),len(P[k])] for k,v in used.items()},open(out/f'usage{s}.json','w'))
    proxy.stdin.close();proxy.wait()
def eval_scores(prob,group,truth,meta,threshold,gap=4):
    res={False:np.zeros(3,np.int64),True:np.zeros(3,np.int64)};err={False:[],True:[]}
    for i,(ref,m) in enumerate(zip(truth,meta)):
        p=peaks(prob[group==i],threshold,gap);v,e=match(p,ref);res[m['weak']]+=v;err[m['weak']].extend(e)
    return {'controlled':stats(res[False],err[False]),'native_proxy':stats(res[True],err[True])}
def train(out):
    A=np.load(out/'train.npz');X=A['X'];Y=A['Y'];sw=A['W'];mu=X.mean(0);sd=np.maximum(X.std(0),.15);X=np.clip((X-mu)/sd,-20,20)
    V=np.load(out/'data1.npz');vX=np.clip((V['X']-mu)/sd,-20,20);gt=json.load(open(out/'truth1.json'));vg=V['group'];C=np.load(out/'data2.npz');cX=np.clip((C['X']-mu)/sd,-20,20);gc=json.load(open(out/'truth2.json'));cg=C['group']
    print('training frames',len(X),'positives',int(Y.sum()),'features',D,flush=True)
    def select(prob,group,g):
        all=[]
        for t in np.arange(.15,.91,.05):
            for gap in (3,4,5):
                a=eval_scores(prob,group,g['truth'],g['meta'],t,gap);score=.78*a['controlled']['f1']+.22*a['native_proxy']['f1'];all.append((score,t,gap,a))
        return max(all,key=lambda z:z[0])
    # Validation only selection, calibration only final threshold, no test reads.
    best=None;rng=np.random.default_rng(96311)
    for run,(h1,h2) in enumerate([(128,64),(96,48)]):
        W=[(rng.standard_normal((a,b))*np.sqrt(2/a)).astype(np.float32) for a,b in [(D,h1),(h1,h2),(h2,1)]];b=[np.zeros(z,np.float32) for z in (h1,h2,1)]
        pars=W+b;mm=[np.zeros_like(p) for p in pars];vv=[np.zeros_like(p) for p in pars];step=0;rb=None
        def pred(a):return expit((np.maximum(0,np.maximum(0,a@W[0]+b[0])@W[1]+b[1])@W[2]+b[2]).ravel())
        for ep in range(18):
            for st in range(0,len(X),512):
                if st==0:order=rng.permutation(len(X))
                ids=order[st:st+512];xx=X[ids];yy=Y[ids]
                h0=xx@W[0]+b[0];d1=(rng.random(h0.shape)>.13).astype(np.float32)/.87;h=np.maximum(0,h0)*d1
                z0=h@W[1]+b[1];d2=(rng.random(z0.shape)>.10).astype(np.float32)/.9;z=np.maximum(0,z0)*d2
                p=expit((z@W[2]+b[2]).ravel());delta=((p-yy)*np.where(yy>0,1.8,1)*sw[ids]/len(ids)).astype(np.float32)[:,None]
                dz=(delta@W[2].T)*(z0>0)*d2;dh=(dz@W[1].T)*(h0>0)*d1
                grads=[xx.T@dh+.00012*W[0],h.T@dz+.00012*W[1],z.T@delta+.00012*W[2],dh.sum(0),dz.sum(0),delta.sum(0)]
                step+=1;lr=.00125*(.4+.6*np.cos(np.pi*ep/36))
                for i,(par,g) in enumerate(zip(pars,grads)):
                    mm[i]=.9*mm[i]+.1*g;vv[i]=.999*vv[i]+.001*g*g;par-=lr*mm[i]/(1-.9**step)/(np.sqrt(vv[i]/(1-.999**step))+1.e-7)
            score,t,gap,scores=select(pred(vX),vg,gt)
            print('candidate',run,'epoch',ep+1,'selection',round(score,4),'controlled',round(scores['controlled']['f1'],4),'native proxy',round(scores['native_proxy']['f1'],4),'threshold',round(t,2),'gap',gap,flush=True)
            if rb is None or score>rb[0]:rb=(score,ep,[p.copy() for p in pars],t,gap,scores)
            elif ep-rb[1]>=5:break
        if best is None or rb[0]>best[0]:best=rb
    w1,w2,w3,b1,b2,b3=best[2]
    def pred(a):return expit((np.maximum(0,np.maximum(0,a@w1+b1)@w2+b2)@w3+b3).ravel())
    score,t,gap,scores=select(pred(cX),cg,gc)
    np.savez(out/'model.npz',mean=mu,scale=sd,w1=w1,w2=w2,w3=w3,b1=b1,b2=b2,b3=b3,threshold=np.float32(t),gap=np.int32(gap))
    json.dump({'validation':best[5],'score':best[0],'calibration':scores,'threshold':float(t),'gap_frames':int(gap),'test_used_for_selection':False},open(out/'selection.json','w'),indent=2)
    print('selected',score,t,gap,flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=base/'research096';out.mkdir(exist_ok=True)
    if not (out/'data3.npz').exists():prepare(base,out)
    train(out)
