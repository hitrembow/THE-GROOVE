"""Research hand-drum specialist. Never export audio, feature rows or names.
Real recordings only; paired audio variants share partitions. All new metrics
are weak folder-label benchmarks, not annotated real-loop or separation metrics.
"""
import json,sys,collections,zipfile,hashlib,re,subprocess
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from recognition093 import feat,normal,cut,stream_detect,read,metrics,C,NAMES,L,SR
from recognition094 import label,sigwave,embed,get_encoder,load_np
import recognition092 as old
K=[6,7,10,16]
def manifest(base,out):
    zp=next((base/'upload').glob('Percussion Pack World and Ethnic Percussion parte 1.zip'))
    rows=[];fps=[];seen=set();invalid=duplicates=generic=0
    with zipfile.ZipFile(zp) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith('.wav') or name.startswith('__MACOSX/') or Path(name).name.startswith('._'):continue
            folder=Path(name).parent.name;nm=Path(name).stem
            if 'Bongos' in folder:
                k=7;g=folder.split('Bongos ')[-1]
                split=3 if g in ('2','7') else 1 if g=='6' else 2 if g=='4' else 0
                family='bongo:'+g
            elif 'Conga' in folder or 'Toms' in folder:
                k=6 if 'Conga' in folder else 10
                index=int(nm.split()[-1]); block=(index-1)//10
                # Consecutive numbered blocks (not independent recording sessions).
                # Complete original and Tube counterpart receive identical split.
                split=3 if block in (2,7,12,16) else 1 if block in (3,10) else 2 if block in (5,14) else 0
                family=f'{k}:block{block}'
            else:
                generic+=1;continue # unknown instruments: no incorrect negatives
            try:sr,a=old.decode(z.read(name))
            except Exception:invalid+=1;continue
            if not len(a) or not np.isfinite(a).all() or np.max(abs(a))<=1e-8:invalid+=1;continue
            key=hashlib.sha256(np.round(a*32767).astype('<i2').tobytes()+str(sr).encode()).hexdigest()
            if key in seen:duplicates+=1;continue
            seen.add(key);fps.append(sigwave(a,sr))
            rows.append(dict(name=name,cat=k,kind='old'+str(k),path=str(zp),family=family,split=split,tube='Tube' in folder,seconds=len(a)/sr,key=key))
    # Keep full families intact including any near-identical cross-family pair.
    q=np.stack(fps);sim=abs(q@q.T)
    for shift in (1,2,4,8,12):
        t=abs(q[:,shift:]@q[:,:-shift].T);sim=np.maximum(sim,np.maximum(t,t.T))
    families={r['family']:r['family'] for r in rows}
    def root(x):
        while families[x]!=x:families[x]=families[families[x]];x=families[x]
        return x
    pairs=0;conflicts=set()
    for i,j in zip(*np.where(np.triu(sim>=.985,1))):
        a,b=rows[i],rows[j]
        if a['cat']!=b['cat']:conflicts.update([a['key'],b['key']]);continue
        if a['family']!=b['family']:
            x,y=root(a['family']),root(b['family']);families[max(x,y)]=min(x,y);pairs+=1
    # If two otherwise disjoint groups merge, the higher-numbered heldout
    # role wins, and none of its members enters training.
    split={}
    for r in rows:
        g=root(r['family']);split[g]=max(split.get(g,0),r['split'])
    for r in rows:r['split']=split[root(r['family'])]
    rows=[r for r in rows if r['key'] not in conflicts]
    audit={'generic_quarantined':generic,'invalid':invalid,'exact_duplicate':duplicates,'cross_label_near_conflicts_excluded':len(conflicts),'near_cross_family_pairs':pairs,
        'split':{str(s):dict(collections.Counter(NAMES[r['cat']]+(' Tube' if r['tube'] else '') for r in rows if r['split']==s)) for s in range(4)},
        'protocol':'Bongo entire numbered group folders split; conga/tom contiguous numbered 10-file blocks; Tube pairs and near-identical cross-family pairs kept together; one commercial bank, not independently recorded cross-bank holdout.'}
    json.dump(rows,open(out/'private_split.json','w'));json.dump(audit,open(out/'audit.json','w'),indent=2);print('audit',json.dumps(audit),flush=True)
    return rows
def build(base,out,rows):
    rng=np.random.default_rng(9521);cli=subprocess.Popen([str(base/'research094/groove_cli094')],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    nu=[collections.defaultdict(list) for _ in range(4)];ctx=[collections.defaultdict(list) for _ in range(4)];zips={};original=[[] for _ in range(4)]
    def wave(r):
        p=r['path']
        if p not in zips:zips[p]=zipfile.ZipFile(p)
        return read(zips[p],r['name'])
    def events(r,group,loop,cap):
        a=wave(r);pts=stream_detect(cli,a)
        if not len(pts):
            q=np.flatnonzero(np.max(abs(a),axis=0)>max(float(np.max(abs(a)))*.025,1e-8));pts=[max(0,int(q[0])-32)] if len(q) else []
        if not loop:pts=pts[:1]
        elif len(pts)>cap:pts=pts[np.sort(rng.choice(len(pts),cap,replace=False))]
        return [w for st in pts if (w:=cut(a,int(st),min(a.shape[1],int(st)+L))) is not None]
    for i,r in enumerate(rows):
        ws=events(r,'new',False,1)
        if ws:
            nu[r['split']][r['kind']].append(ws)
            if not r['tube']:original[r['split']].append((r['kind'],ws[0]))
        if (i+1)%300==0:print('new segmented',i+1,'/',len(rows),flush=True)
    prev=json.load(open(base/'research093/private_split.json'));prev4=json.load(open(base/'research094/private_new_split.json'))
    for i,r in enumerate(prev+prev4):
        k='old'+str(r['cat']) if 'cat' in r else r['kind']
        if k in ('hybrid','ride'):continue
        if k.startswith('old'):
            if int(k[3:]) not in range(16):continue
            loop=r['seconds']>=.85 and not r['pack'].startswith(('808','909'))
        else:loop=r['loop']
        # Only known named source banks; weak mixed-loop context excluded from
        # new controlled benchmark except named instrument loops as used before.
        ws=events(r,'old',loop,4)
        if ws:ctx[r['split']][k].append(ws)
        if not loop and ws and r['split']!=0 and k not in ('old6','old7','old10'):
            original[r['split']].append((k,ws[0]))
        if (i+1)%300==0:print('historical segmented',i+1,flush=True)
    cli.stdin.close();cli.wait()
    for z in zips.values():z.close()
    print('pools',[[{k:len(v) for k,v in d.items()} for d in q] for q in (nu,ctx)],flush=True)
    ir=[]
    for _ in range(24):
        rt=rng.uniform(.25,1.8);h=rng.normal(size=int(.5*SR)).astype(np.float32)*np.exp(-np.arange(int(.5*SR))*6.908/(rt*SR))
        h=signal.sosfilt(signal.butter(1,rng.uniform(3000,15000),fs=SR,output='sos'),h).astype(np.float32)
        h=np.pad(h,(int(rng.uniform(0,.02)*SR),0));h/=max(float(np.linalg.norm(h)),1e-8);ir.append(h)
    def aug(x,kind):
        x=x.copy()
        if kind==1:x=signal.sosfilt(signal.butter(2,rng.uniform(950,12500),fs=SR,output='sos'),x,axis=-1)
        elif kind==2:x=signal.sosfilt(signal.butter(2,rng.uniform(80,1300),btype='highpass',fs=SR,output='sos'),x,axis=-1)
        elif kind==3:x=np.tanh(x*rng.uniform(.45,2.4))
        elif kind==4:
            wet=rng.uniform(.08,.50);x=(1-wet)*x+wet*signal.fftconvolve(x,ir[rng.integers(len(ir))][None,:],axes=-1)[:,:L]
        elif kind==5:
            d=int(rng.uniform(.025,.15)*SR);x[:,d:]+=x[:,:-d]*rng.uniform(.10,.45)
        elif kind==6:
            pos=np.arange(L)*rng.uniform(.88,1.13);x=np.stack([np.interp(pos,np.arange(L),c,right=0) for c in x])
        elif kind==7:x=np.sign(x)*abs(x)**rng.uniform(.65,.94)
        elif kind==8:
            mid=x.mean(0);side=(x[0]-x[1])/2*rng.uniform(.35,1.35);x=np.stack([mid+side,mid-side])
        return normal(x)
    def choose(pool,k):
        rec=pool[k][rng.integers(len(pool[k]))];return rec[rng.integers(len(rec))]
    def mark(k,y,m):
        yy,mm=label(k);y[:]=np.maximum(y,yy);m[:]=np.minimum(m,mm);m[y>0]=1
    for s,n in enumerate([15000,1400,1400,2600]):
        N=nu[s];O=ctx[s];nkeys=list(N);okeys=list(O)
        XX=[];YY=[];MM=[];WW=[];mixes=[];aids=[]
        for start in range(0,n,128):
            count=min(128,n-start);w=np.zeros((count,2,L),np.float32);y=np.zeros((count,C),np.float32);m=np.ones_like(y);mix=np.zeros(count,np.int8);aid=np.zeros(count,np.int8)
            for i in range(count):
                # Balance authentic conga/bongo/tom, with other drums negative;
                # use held-out historical context only in its own split.
                primary=N if rng.random()<.78 else O
                k=rng.choice(nkeys if primary is N else okeys);effect=int(rng.integers(9));aid[i]=effect
                w[i]=aug(choose(primary,k),effect);mark(k,y[i],m[i])
                if rng.random()<.72:
                    # Distinguish hand drums from toms and from one another.
                    p=N if rng.random()<.42 else O
                    ks=[z for z in (nkeys if p is N else okeys) if z!=k]
                    k2=rng.choice(ks);offset=int(rng.integers(0,1000));other=aug(choose(p,k2),int(rng.integers(9)))
                    w[i,:,offset:]+=other[:,:L-offset]*10**(rng.uniform(-16,4)/20);mark(k2,y[i],m[i]);mix[i]=1
                if rng.random()<.12:
                    # Real closely repeated stroke, not synthesized percussion.
                    offset=int(rng.uniform(.035,.12)*SR);w[i,:,offset:]+=aug(choose(primary,k),0)[:,:L-offset]*10**(rng.uniform(-15,-4)/20)
                if rng.random()<.10:
                    end=int(rng.uniform(.07,.38)*SR);w[i,:,end:]=0;w[i,:,end-80:end]*=np.linspace(1,0,80)
                w[i]=normal(w[i])
            XX.append(feat(w));YY.append(y);MM.append(m);mixes.append(mix);aids.append(aid)
            if s:WW.append(w)
            if start%4096==0:print('generated',s,start,'/',n,flush=True)
        np.savez(out/f'data{s}.npz',X=np.concatenate(XX),Y=np.concatenate(YY),M=np.concatenate(MM),mix=np.concatenate(mixes),A=np.concatenate(aids))
        if s:np.save(out/f'waves{s}.npy',np.concatenate(WW))
        if s:
            # Original WAVs, unaugmented, one window per file.
            k=[k for k,w in original[s]];ww=np.stack([w for _,w in original[s]]);ym=[label(v) for v in k]
            np.savez(out/f'original{s}.npz',X=feat(ww),Y=np.stack([a for a,b in ym]),M=np.stack([b for a,b in ym]),kind=np.array(k));np.save(out/f'original_waves{s}.npy',ww)
            print('original',s,dict(collections.Counter(k)),flush=True)
def train(base,out,raw=False):
    enc=[get_encoder(base/'TheGroove/src',k) for k in ('general','specialist')]
    roots=[base/'research093',base/'research094',out]
    D=[[load_np(p/f'data{s}.npz') for s in (0,1,2)] for p in roots]
    O=[load_np(out/f'original{s}.npz') for s in (1,2)]
    prior=np.load(roots[1]/'transfer_model.npz');mu=prior['mean'];sd=prior['scale']
    if raw:
        raw_tr=np.concatenate([d[0]['X'] for d in D])
        mu=np.r_[mu,raw_tr.mean(0)];sd=np.r_[sd,np.maximum(raw_tr.std(0),.12)];del raw_tr
    def norm(d):
        x=embed(d['X'],enc)
        if raw:x=np.concatenate([x,d['X']],1)
        return np.clip((x-mu)/sd,-20,20)
    X=np.concatenate([norm(d[0]) for d in D]);Y=np.concatenate([d[0]['Y'][:,K] for d in D]);M=np.concatenate([d[0]['M'][:,K] for d in D])
    V=[d[1] for d in D]+[O[0]];Cal=[d[2] for d in D]+[O[1]];vx=[norm(d) for d in V];cx=[norm(d) for d in Cal]
    # Give new data (real isolated hand drums and mixtures) substantial weight,
    # and keep historical replay to preserve generalization.
    weights=np.concatenate([np.full(len(d[0]['Y']),v,np.float32) for d,v in zip(D,[.65,.85,1.4])])
    pos=np.clip(((M*(1-Y)).sum(0))/np.maximum((M*Y).sum(0),1),1,12)**.48
    def score(p,ds,t):
        vals=[]
        for d,pr in zip(ds,p):
            yy=d['Y'][:,K];mm=d['M'][:,K];pred=pr>=t
            f=2*(yy*pred*mm).sum(0)/np.maximum(1,((yy+pred)*mm).sum(0))
            vals.append(f)
        return np.stack(vals)
    def calibrate(p,ds):
        t=np.zeros(4,np.float32)
        for k in range(4):
            q=[]
            for z in np.arange(.10,.91,.025):
                v=score(p,ds,np.full(4,z))[:,k]
                # Prioritize both old and new controlled mixtures, secondarily dry.
                q.append((.18*v[0]+.20*v[1]+.37*v[2]+.25*v[3]-.10*(max(v)-min(v)),-abs(z-.5),z))
            t[k]=max(q)[2]
        return t
    def evaluate(p,ds):
        t=calibrate(p,ds);f=score(p,ds,t)
        return float(np.mean(.18*f[0]+.20*f[1]+.37*f[2]+.25*f[3]-.10*(f.max(0)-f.min(0)))),t,f
    candidates=[]
    # Linear reference adapter, calibrated on validation only for selection.
    for c in (() if raw else (.005,.035)):
        W=np.zeros((X.shape[1],4),np.float32);b=np.zeros(4,np.float32)
        for k in range(4):
            mask=M[:,k]>0;w=weights[mask]*np.where(Y[mask,k]>0,pos[k],1)
            lr=LogisticRegression(C=c,max_iter=110).fit(X[mask],Y[mask,k],sample_weight=w);W[:,k]=lr.coef_[0];b[k]=lr.intercept_[0]
        p=[expit(x@W+b) for x in vx];v,t,f=evaluate(p,V);candidates.append((v,'linear',dict(w1=W,b1=b),f));print('linear',c,v,f.round(3),flush=True)
    # Multi-label nonlinear head, masked BCE, dropout, historical replay.
    for seed in ((9553,) if raw else (9551,9552)):
        rng=np.random.default_rng(seed);H=128 if not raw else 160;J=64;dims=[X.shape[1],H,J,4];W=[(rng.standard_normal((a,b))*np.sqrt(2/a)).astype(np.float32) for a,b in zip(dims,dims[1:])];b=[np.zeros(k,np.float32) for k in dims[1:]]
        pars=W+b;moment=[np.zeros_like(p) for p in pars];var=[np.zeros_like(p) for p in pars];step=0;best=None
        def pred(x):return expit(np.maximum(0,np.maximum(0,x@W[0]+b[0])@W[1]+b[1])@W[2]+b[2])
        for ep in range(26):
            order=rng.permutation(len(X))
            for start in range(0,len(X),256):
                ids=order[start:start+256];xx=X[ids]*((rng.random((len(ids),X.shape[1]))>.035)/.965).astype(np.float32);yy=Y[ids]
                h0=xx@W[0]+b[0];d1=(rng.random(h0.shape)>.14).astype(np.float32)/.86;h=np.maximum(0,h0)*d1
                z0=h@W[1]+b[1];d2=(rng.random(z0.shape)>.12).astype(np.float32)/.88;z=np.maximum(0,z0)*d2
                p=expit(z@W[2]+b[2]);delta=((p-yy)*np.where(yy>0,pos,1)*M[ids]*weights[ids,None]/len(ids)).astype(np.float32)
                dz=(delta@W[2].T)*(z0>0)*d2;dh=(dz@W[1].T)*(h0>0)*d1
                grads=[xx.T@dh+.00018*W[0],h.T@dz+.00018*W[1],z.T@delta+.00018*W[2],dh.sum(0),dz.sum(0),delta.sum(0)]
                step+=1;lr=.00125*(.4+.6*np.cos(np.pi*ep/52))
                for i,(par,g) in enumerate(zip(pars,grads)):
                    moment[i]=.9*moment[i]+.1*g;var[i]=.999*var[i]+.001*g*g;par-=lr*moment[i]/(1-.9**step)/(np.sqrt(var[i]/(1-.999**step))+1e-7)
            v,t,f=evaluate([pred(x) for x in vx],V)
            print('mlp',seed,ep+1,round(v,5),f.round(3).tolist(),flush=True)
            if best is None or v>best[0]:best=(v,ep,{f'{k}{j+1}':a.copy() for k,ls in [('w',W),('b',b)] for j,a in enumerate(ls)},f)
            elif ep-best[1]>=6:break
        candidates.append((best[0],'mlp',best[2],best[3]))
    v,mode,pars,f=max(candidates,key=lambda x:x[0])
    def predict(x):
        if mode=='linear':return expit(x@pars['w1']+pars['b1'])
        return expit(np.maximum(0,np.maximum(0,x@pars['w1']+pars['b1'])@pars['w2']+pars['b2'])@pars['w3']+pars['b3'])
    t=calibrate([predict(x) for x in cx],Cal)
    np.savez(out/('model_raw.npz' if raw else 'model.npz'),mean=mu,scale=sd,mode=np.array(0 if mode=='linear' else 1),threshold=t,active=np.array(K),**pars)
    json.dump({'selection':mode,'validation_score':v,'validation_F1_by_benchmark':f.tolist(),'candidates':[(a,b) for a,b,_,_ in candidates],'thresholds':t.tolist(),'calibration_F1':score([predict(x) for x in cx],Cal,t).tolist(),'test_used_for_selection':False},open(out/('selection_raw.json' if raw else 'selection.json'),'w'),indent=2)
    for key,d in [('newtest',load_np(out/'data3.npz')),('original',load_np(out/'original3.npz')),('oldtest',load_np(roots[0]/'data3.npz')),('094test',load_np(roots[1]/'data3.npz'))]:
        np.save(out/f'{key}_python{"_raw" if raw else ""}.npy',predict(norm(d)))
    print('selected',mode,v,t,flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=base/'research095';out.mkdir(exist_ok=True)
    if not (out/'data3.npz').exists():build(base,out,manifest(base,out))
    train(base,out,raw="--raw" in sys.argv)
