"""Known-event stress test on new heldout authentic hits, not real commercial loops.
No generated instruments: only placement of original WAV excerpts. Evaluate
onset detection + event-window head, not the production stem separation path.
"""
import json,sys,struct,subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from recognition093 import C,NAMES,L,SR,normal,cut,stream_detect
from recognition094 import label
base=Path(sys.argv[1]).resolve();out=base/'research095';prev=base/'research094';rng=np.random.default_rng(95231)
d=np.load(out/'original3.npz');a=np.load(out/'original_waves3.npy',mmap_mode='r')
pools={k:np.flatnonzero(d['kind']==k) for k in ('old6','old7','old10','closed','open','clap','snare','shaker')}
pools={k:v for k,v in pools.items() if len(v)}
m=np.load(out/'model.npz');bt=np.r_[np.fromstring(subprocess.check_output([str(prev/'groove_cli094'),'--thresholds']).decode(),sep=' '),.5,.5];t4=np.load(prev/'transfer_model.npz')['threshold'];t5=t4.copy();t5[[6,7,10,16]]=m['threshold'];ts=[bt,t4,t5]
modes=['--presence','--094','--095'];exes=[prev/'groove_cli094',prev/'groove_cli094',out/'groove_cli095']
ps=[subprocess.Popen([str(e),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE) for e,mode in zip(exes,modes)]
det=subprocess.Popen([str(prev/'groove_cli094'),'--detect-default'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
names=['0.9.2','0.9.4','0.9.5 research'];classes=[6,7,10,16];stats=np.zeros((3,4,3),np.int64);onset=np.zeros(3,np.int64);count=0
def predict(p,w,mode):
    p.stdin.write(struct.pack('<I',w.shape[1]));p.stdin.write(np.ascontiguousarray(w,dtype='<f4').tobytes());p.stdin.flush()
    n=15 if mode=='--presence' else 17;b=p.stdout.read(n*4)
    if len(b)!=n*4:raise RuntimeError('probe closed')
    v=np.frombuffer(b,dtype='<f4').copy()
    if n==15:v=np.r_[v,0,max(v[6],v[7])]
    return v
for b in range(32):
    bpm=float(rng.uniform(124,130));step=SR*60/bpm/4;length=int(step*32);wave=np.zeros((2,length),np.float32);truth={}
    def insert(k,st,db):
        j=int(rng.choice(pools[k]));w=np.asarray(a[j]);n=min(L,length-st)
        if n<64:return
        wave[:,st:st+n]+=w[:,:n]*10**(db/20);y=label(k)[0];truth[st]=np.maximum(truth.get(st,np.zeros(C)),y)
    # Authentic source strokes arranged on a two-bar grid; offbeat hand drums
    # jittered, quiet ghost notes, repeated strokes and coincident classes.
    for i in range(32):
        st=min(length-64,max(0,int(i*step)))
        if i%4==2 and 'open' in pools:insert('open',st,-5)
        if i%8==4 and 'clap' in pools:insert('clap',st,-3)
        if i%4==1 and 'closed' in pools:insert('closed',st,-7)
        if rng.random()<.30 and 'shaker' in pools:insert('shaker',st,-12)
        if rng.random()<.36:
            k=rng.choice(['old6','old7','old10'],p=[.44,.44,.12]);pos=min(length-64,max(0,st+int(rng.uniform(-.015,.026)*SR)))
            # Align simultaneous hits exactly for one multilabel reference.
            if st in truth and rng.random()<.35:pos=st
            insert(k,pos,float(rng.uniform(-15,0)))
            if k in ('old6','old7') and rng.random()<.14:insert('old7' if k=='old6' else 'old6',pos,float(rng.uniform(-17,-8)))
    wave/=max(np.max(abs(wave)),1e-8)
    hits=stream_detect(det,wave)
    ref=np.array(sorted(truth));tolerance=int(.020*SR)
    # Match nearest event groups within +/-20 ms; grouping nearby distinct
    # sources uses union in the reference to avoid penalizing one coincident hit.
    groups=[]
    for r in ref:
        if groups and r-groups[-1][0]<=tolerance:
            groups[-1][1]=np.maximum(groups[-1][1],truth[r])
        else:groups.append([r,truth[r]])
    ref=np.array([r for r,y in groups]);Y=np.stack([y for r,y in groups])
    cost=abs(ref[:,None]-hits[None,:]) if len(hits) else np.empty((len(ref),0));ri,hi=linear_sum_assignment(cost) if len(hits) else ([],[])
    match={int(h):int(r) for r,h in zip(ri,hi) if cost[r,h]<=tolerance}
    matched=set(match.values());onset+=np.array([len(match),len(hits)-len(match),len(ref)-len(match)])
    for h,st in enumerate(hits):
        # Same observation window for every model, truncated at the next hit.
        end=int(hits[h+1]) if h+1<len(hits) else length
        w=cut(wave,int(st),min(end,int(st)+L))
        y=Y[match[h]] if h in match else np.zeros(C)
        for mi,(p,mode,t) in enumerate(zip(ps,modes,ts)):
            v=predict(p,w,mode) if w is not None else np.zeros(C);pred=v>=t
            for j,k in enumerate(classes):stats[mi,j]+=np.array([int(y[k] and pred[k]),int(not y[k] and pred[k]),int(y[k] and not pred[k])])
    for r,y in enumerate(Y):
        if r not in matched:
            for j,k in enumerate(classes):stats[:,j,2]+=int(y[k])
    count+=len(ref)
for p in ps+[det]:p.stdin.close();p.wait()
result={'loops':32,'reference_event_groups':count,'onset_match_tolerance_ms':20,'onset':{'tp':int(onset[0]),'fp':int(onset[1]),'fn':int(onset[2]),'f1':float(2*onset[0]/max(1,2*onset[0]+onset[1]+onset[2]))},'classes':{},'notes':'Programmatically arranged authentic heldout one-shot excerpts; no synthesized percussion. Default onset detector, shared next-hit-limited windows, matching within 20ms. Not original loop recordings or production separation path; metrics include missed onsets.'}
for mi,name in enumerate(names):
    result['classes'][name]={}
    for j,k in enumerate(classes):
        tp,fp,fn=map(int,stats[mi,j]);result['classes'][name][NAMES[k]]={'f1':2*tp/max(1,2*tp+fp+fn),'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'tp':tp,'fp':fp,'fn':fn}
json.dump(result,open(out/'loop_stress.json','w'),indent=2);print(json.dumps(result),flush=True)
