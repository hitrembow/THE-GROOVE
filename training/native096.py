"""Additional native rhythm refinement from all named historical hand-drum loops.
Proxy onsets are weak, not exact annotations. Real audio only; clean/mixture
benchmarks remain group-disjoint. No audio or individual features distributed.
"""
import json,sys,subprocess
from pathlib import Path
import numpy as np
from scipy.special import expit
from handdrum096 import get_pools,frames,eval_scores,SR,HOP,FAMILY
from recognition093 import stream_detect
def build(base,out):
    pools,loops=get_pools(base,out);rng=np.random.default_rng(96347)
    proxy=subprocess.Popen([str(base/'research095/groove_cli095')],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    for s in range(4):
        P=pools[s];other=[k for k in P if k not in FAMILY];XX=[];YY=[];WW=[];groups=[];truth=[];meta=[];raw={}
        order=rng.permutation(len(loops[s]))
        for jj,j in enumerate(order):
            src,k=loops[s][j];bpm=float(rng.uniform(124,130));step=SR*60/bpm/4;length=min(int(step*32),src.shape[1])
            wave=src[:,:length].copy();wave/=max(float(np.sqrt(np.mean(wave**2))),1e-5)
            ref=list(stream_detect(proxy,wave));ref=sorted(int(v) for v in ref if 0<=v<length)
            grouped=[]
            for v in ref:
                if not grouped or v-grouped[-1]>=int(.017*SR):grouped.append(v)
            # clean stem level and authentic nonfamily accompaniment
            wave*=float(rng.uniform(.20,1.05))
            for i in range(32):
                st=int(i*step)
                if st>=length-64:break
                if rng.random()<.54:
                    typ=rng.choice(other);x=P[typ][rng.integers(len(P[typ]))];n=min(length-st,x.shape[1]);wave[:,st:st+n]+=x[:,:n]*10**(rng.uniform(-13,2)/20)
            wave/=max(float(abs(wave).max()),1.e-8);X=frames(wave);T=len(X);Y=np.zeros(T,np.float32)
            ix=np.clip(np.round(np.array(grouped,dtype=float)/HOP).astype(int),0,T-1)
            for i in ix:Y[max(0,i-1):min(T,i+2)]=1
            if s==0:
                pos=np.flatnonzero(Y>0);neg=np.flatnonzero(Y==0);ng=rng.choice(neg,min(len(neg),max(120,len(pos)*3)),replace=False);ids=np.r_[pos,ng];XX.append(X[ids]);YY.append(Y[ids]);WW.append(np.where(Y[ids]>0,.45,.16).astype(np.float32))
            else:
                XX.append(X);YY.append(Y);groups.append(np.full(T,jj,np.int32));truth.append(grouped);meta.append({'weak':True,'family_hint':k,'n':len(grouped),'bpm':bpm});raw[str(jj)]=wave
            if (jj+1)%80==0:print('native',s,jj+1,'/',len(order),flush=True)
        if s==0:np.savez(out/'native_train.npz',X=np.concatenate(XX),Y=np.concatenate(YY),W=np.concatenate(WW))
        else:
            np.savez(out/f'native_data{s}.npz',X=np.concatenate(XX),Y=np.concatenate(YY),group=np.concatenate(groups));np.savez(out/f'native_waves{s}.npz',**raw);json.dump({'truth':truth,'meta':meta},open(out/f'native_truth{s}.json','w'))
        print('native complete',s,len(order),flush=True)
    proxy.stdin.close();proxy.wait()
def refine(out):
    m=np.load(out/'model.npz');mu=m['mean'];sd=m['scale']
    A=np.load(out/'train.npz');B=np.load(out/'native_train.npz');X=np.concatenate([A['X'],B['X']]);Y=np.r_[A['Y'],B['Y']];sw=np.r_[A['W'],B['W']];X=np.clip((X-mu)/sd,-20,20)
    VV=[];CC=[]
    for s,ls in ((1,VV),(2,CC)):
        for prefix in ('','native_'):
            d=np.load(out/f'{prefix}data{s}.npz');g=json.load(open(out/f'{prefix}truth{s}.json'));ls.append((np.clip((d['X']-mu)/sd,-20,20),d['group'],g))
    W=[m[f'w{i}'].copy() for i in range(1,4)];b=[m[f'b{i}'].copy() for i in range(1,4)]
    pars=W+b;rng=np.random.default_rng(9662);mm=[np.zeros_like(p) for p in pars];vv=[np.zeros_like(p) for p in pars];step=0
    def pred(a):return expit((np.maximum(0,np.maximum(0,a@W[0]+b[0])@W[1]+b[1])@W[2]+b[2]).ravel())
    def evaluate(ls):
        prob=[pred(x) for x,_,_ in ls];vals=[]
        for t in np.arange(.15,.91,.05):
            for gap in (3,4,5):
                scores=[eval_scores(p,groups,g['truth'],g['meta'],t,gap) for p,(_,groups,g) in zip(prob,ls)]
                # More independent weak source loops without sacrificing exact
                # event ground truth on controlled placement.
                score=.72*scores[0]['controlled']['f1']+.08*scores[0]['native_proxy']['f1']+.20*scores[1]['native_proxy']['f1']
                vals.append((score,float(t),gap,scores))
        return max(vals,key=lambda z:z[0])
    score,t,gap,scores=evaluate(VV);best=(score,-1,[p.copy() for p in pars],t,gap,scores);print('warm base',score,scores,flush=True)
    for ep in range(10):
        order=rng.permutation(len(X))
        for st in range(0,len(X),512):
            ids=order[st:st+512];xx=X[ids];yy=Y[ids]
            h0=xx@W[0]+b[0];d1=(rng.random(h0.shape)>.13).astype(np.float32)/.87;h=np.maximum(0,h0)*d1
            z0=h@W[1]+b[1];d2=(rng.random(z0.shape)>.10).astype(np.float32)/.9;z=np.maximum(0,z0)*d2
            p=expit((z@W[2]+b[2]).ravel());delta=((p-yy)*np.where(yy>0,1.8,1)*sw[ids]/len(ids)).astype(np.float32)[:,None]
            dz=(delta@W[2].T)*(z0>0)*d2;dh=(dz@W[1].T)*(h0>0)*d1
            grads=[xx.T@dh+.00012*W[0],h.T@dz+.00012*W[1],z.T@delta+.00012*W[2],dh.sum(0),dz.sum(0),delta.sum(0)]
            step+=1;lr=.00045*(.5+.5*np.cos(np.pi*ep/20))
            for i,(par,g) in enumerate(zip(pars,grads)):
                mm[i]=.9*mm[i]+.1*g;vv[i]=.999*vv[i]+.001*g*g;par-=lr*mm[i]/(1-.9**step)/(np.sqrt(vv[i]/(1-.999**step))+1.e-7)
        score,t,gap,scores=evaluate(VV)
        print('native refine',ep+1,round(score,4),round(scores[0]['controlled']['f1'],4),round(scores[1]['native_proxy']['f1'],4),flush=True)
        if score>best[0]:best=(score,ep,[p.copy() for p in pars],t,gap,scores)
        elif ep-best[1]>=4:break
    for p,q in zip(pars,best[2]):p[:]=q
    score,t,gap,scores=evaluate(CC)
    np.savez(out/'model_refined.npz',mean=mu,scale=sd,w1=W[0],w2=W[1],w3=W[2],b1=b[0],b2=b[1],b3=b[2],threshold=np.float32(t),gap=np.int32(gap))
    json.dump({'selected_refinement_epoch':best[1]+1,'validation':best[5],'calibration':scores,'selection_score':best[0],'threshold':t,'gap_frames':gap,'test_used_for_selection':False},open(out/'native_selection.json','w'),indent=2)
    print('refined selected',best[1]+1,score,t,gap,flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=base/'research096'
    if not (out/'native_data3.npz').exists():build(base,out)
    if '--build-only' not in sys.argv:refine(out)
