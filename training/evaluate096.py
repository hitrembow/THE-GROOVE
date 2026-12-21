"""Fair one-to-one family onset comparisons using actual compiled C++.
New controlled placement tests, repeated 095 diagnostic, weak native-source
proxy, and dry isolated hits. No accuracy claim on human-labelled commercial
mixed loops or on instrument separation.
"""
import json,sys,struct,subprocess
from pathlib import Path
import numpy as np
from scipy.special import expit
from recognition093 import cut,L,SR,stream_detect
from recognition094 import label
from handdrum096 import match,stats,frames
base=Path(sys.argv[1]).resolve();out=base/'research096';prev=base/'research095'
names=['0.9.2','0.9.4','0.9.5','0.9.6 family'];modes=['--presence','--094','--095']
bt=np.r_[np.fromstring(subprocess.check_output([str(prev/'groove_cli095'),'--thresholds']).decode(),sep=' '),.5,.5];t4=np.load(base/'research094/transfer_model.npz')['threshold'];t5=t4.copy();t5[[6,7,10,16]]=np.load(prev/'model.npz')['threshold'];ts=[bt,t4,t5]
baseline_only='--baseline-only' in sys.argv
m=None if baseline_only else np.load(out/'model_final.npz')
def python_prob(X):
    x=np.clip((X-m['mean'])/m['scale'],-20,20)
    return expit((np.maximum(0,np.maximum(0,x@m['w1']+m['b1'])@m['w2']+m['b2'])@m['w3']+m['b3']).ravel())
def process(exe,mode):return subprocess.Popen([str(exe),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def send(p,w):
    p.stdin.write(struct.pack('<I',w.shape[1]));p.stdin.write(np.ascontiguousarray(w,dtype='<f4').tobytes());p.stdin.flush()
def scores(p,w,mode):
    send(p,w);n=15 if mode=='--presence' else 17;b=p.stdout.read(4*n)
    if len(b)!=n*4:raise RuntimeError('probe closed')
    v=np.frombuffer(b,dtype='<f4')
    return max(v[6],v[7]) if mode=='--presence' else v[16]
def counts(p,w,dtype):
    send(p,w);b=p.stdout.read(4)
    if len(b)!=4:raise RuntimeError('probe closed')
    n=struct.unpack('<I',b)[0];return np.frombuffer(p.stdout.read(n*4),dtype=dtype)
def legacy(w,ps,det):
    hits=stream_detect(det,w);result=[[] for _ in ps]
    for j,st in enumerate(hits):
        end=int(hits[j+1]) if j+1<len(hits) else w.shape[1];x=cut(w,int(st),min(end,int(st)+L))
        if x is None:continue
        for i,(p,mode,t) in enumerate(zip(ps,modes,ts)):
            prob=scores(p,x,mode)
            # Original baseline family max, threshold .5 per 095 stress test.
            if prob>=t[16]:result[i].append(int(st))
    return result
def repeated():
    rng=np.random.default_rng(95231);d=np.load(prev/'original3.npz');a=np.load(prev/'original_waves3.npy',mmap_mode='r')
    pools={k:np.flatnonzero(d['kind']==k) for k in ('old6','old7','old10','closed','open','clap','snare','shaker')};pools={k:v for k,v in pools.items() if len(v)}
    for b in range(32):
        bpm=float(rng.uniform(124,130));step=SR*60/bpm/4;length=int(step*32);wave=np.zeros((2,length),np.float32);truth={}
        def insert(k,st,db):
            j=int(rng.choice(pools[k]));w=np.asarray(a[j]);n=min(L,length-st)
            if n<64:return
            wave[:,st:st+n]+=w[:,:n]*10**(db/20);y=label(k)[0];truth[st]=np.maximum(truth.get(st,np.zeros(17)),y)
        for i in range(32):
            st=min(length-64,max(0,int(i*step)))
            if i%4==2 and 'open' in pools:insert('open',st,-5)
            if i%8==4 and 'clap' in pools:insert('clap',st,-3)
            if i%4==1 and 'closed' in pools:insert('closed',st,-7)
            if rng.random()<.30 and 'shaker' in pools:insert('shaker',st,-12)
            if rng.random()<.36:
                k=rng.choice(['old6','old7','old10'],p=[.44,.44,.12]);pos=min(length-64,max(0,st+int(rng.uniform(-.015,.026)*SR)))
                if st in truth and rng.random()<.35:pos=st
                insert(k,pos,float(rng.uniform(-15,0)))
                if k in ('old6','old7') and rng.random()<.14:insert('old7' if k=='old6' else 'old6',pos,float(rng.uniform(-17,-8)))
        wave/=max(np.max(abs(wave)),1e-8)
        groups=[]
        for r in sorted(truth):
            if groups and r-groups[-1][0]<=int(.020*SR):groups[-1][1]=np.maximum(groups[-1][1],truth[r])
            else:groups.append([r,truth[r]])
        yield wave,[r for r,y in groups if y[16]>0],{'weak':False,'has_hand':True}
def from_archive(prefix):
    W=np.load(out/f'{prefix}waves3.npz');gt=json.load(open(out/f'{prefix}truth3.json'))
    for i,(ref,metadata) in enumerate(zip(gt['truth'],gt['meta'])):yield W[str(i)],ref,metadata
def originals():
    W=np.load(prev/'original_waves3.npy',mmap_mode='r');ds=np.load(prev/'original3.npz')
    for w,y,k in zip(W,ds['Y'],ds['kind']):yield w,[0] if y[16]>0 else [],{'weak':False,'has_hand':bool(y[16]),'kind':str(k)}
ps=[process(prev/'groove_cli095',mode) for mode in modes];det=process(prev/'groove_cli095','--detect-default');new=None if baseline_only else process(out/'groove_cli096','--096');probe=None if baseline_only else process(out/'groove_cli096','--096-scores')
def bench(rows,key):
    data={g:np.zeros((4,3),np.int64) for g in ('controlled','native_proxy','no_hand')};errors={g:[[] for _ in names] for g in data};counts_by={g:0 for g in data};parity=[];raw=[]
    cache=out/f'{key}_legacy.json';cached=json.load(open(cache)) if cache.exists() else None;stored=[]
    for i,(w,ref,meta) in enumerate(rows):
        preds=cached[i] if cached is not None else legacy(w,ps,det)
        if cached is None:stored.append([list(map(int,p)) for p in preds])
        if baseline_only:
            if i%20==0:print('baseline',key,i,flush=True)
            continue
        preds=list(preds)+[counts(new,w,'<u4')];g='native_proxy' if meta['weak'] else 'controlled'
        for group in [g]+(['no_hand'] if not ref else []):
            counts_by[group]+=1
            for j,p in enumerate(preds):
                v,e=match(p,ref);data[group][j]+=v;errors[group][j].extend(e)
        if i<8 and key!='originals':
            p=counts(probe,w,'<f4');q=python_prob(frames(w))
            if len(p)==len(q):parity.append(float(np.mean(abs(p-q))))
        if i%20==0:print(key,i,flush=True)
    if cached is None:json.dump(stored,open(cache,'w'))
    if baseline_only:return {}
    res={g:{'files':counts_by[g],**{n:stats(data[g][j],errors[g][j]) for j,n in enumerate(names)}} for g in data if counts_by[g]}
    res['cpp_python_mean_abs_error']=float(np.mean(parity)) if parity else None
    return res
results={}
for key,rows in [('fresh',from_archive('')),('native_all',from_archive('native_')),('repeat095',repeated()),('originals',originals())]:
    results[key]=bench(rows,key);print(key,json.dumps(results[key]),flush=True)
for p in ps+[det]+([] if baseline_only else [new,probe]):p.stdin.close();p.wait()
if baseline_only:sys.exit(0)
json.dump({'runs':results,'protocol':'One-to-one within 20 ms using family-only event truth. Fresh uses 80 new arrangements from heldout source recordings, repeated 095 is prior diagnostic regenerated, native_all uses named isolated genuine family loops with automatically derived proxy onsets and authentic nonfamily accompaniment; not annotated real mixed loops. Original-source test compares detection at first attack and counts extra tail hits as false positives. Release detector unchanged.'},open(out/'compiled_metrics.json','w'),indent=2)
