"""OFFGRID real-drum corpus. User confirmed explicit ML/distribution rights.
No generated drum sounds, no audio written to weights. Groups split before augmentation.
Mixed percussion loops have no event-level labels and are audit-only.
"""
import os,sys,io,zipfile,hashlib,collections,re,json,math,warnings,time
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score,precision_recall_fscore_support,confusion_matrix
from sklearn.neural_network import MLPClassifier
import scipy
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'training'/'real_output'; OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(20261221)
SR=44100; N=1024
NAMES=['OpenHat','ClosedHat','HiHat','Shaker','Clap','Snare','Conga','Bongo','Timbale']
C=len(NAMES); B=22
FREQ=np.fft.rfftfreq(N,1/SR)
LIMIT=np.geomspace(65,20000,B+1)
BMAP=np.clip(np.searchsorted(LIMIT,FREQ,side='right')-1,0,B-1)
BM=np.eye(B,dtype=np.float32)[BMAP]
WIN=np.hanning(N).astype(np.float32)
# 0 to 260 ms; time structure distinguishes open/choked hats and clap/snare.
STARTS=np.round(np.array([0,8,24,44,74,114,174,234])*SR/1000).astype(int)
L=int(.270*SR); EWIN=round(.004*SR); EB=28
D=len(STARTS)*(B+3)+EB
MIXED={'MIXED LOOPS','MINIMAL HOUSE','DISCO','UK GARAGE','AFRO : TRIBAL','FUNKY HOUSE','HOUSE','TECH HOUSE'}
LABELS={'OPEN HATS':0,'CLOSED HATS':1,'HI HATS':2,'SHAKERS':3,'SHAKERS HOUSE':3,'SHAKERS (NOT HOUSE)':3,'CLAPS':4,'SNARES':5,'CONGAS':6,'BONGOS':7,'TIMBALES':8}
def group(name):
    s=re.sub(r'[^a-z0-9]+','_',name.lower()).strip('_')
    parts=s.split('_')
    # Pack-prefix grouping: keep multiple versions from a source collection together
    # (including bpm/pattern versions). For generic names, use normalized basename.
    pre=[]
    for p in parts[:4]:
        if p.isdigit() or p in ['loop','drum','kit','hat','hihat','clap','snare','perc','percussion','bpm','one','shot']:break
        if re.search(r'\d{2,3}bpm',p):break
        pre.append(p)
        if len(pre)>=3:break
    return '_'.join(pre) if pre else re.sub(r'\d+','',s)[:28]
def audio(raw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); sr,x=wavfile.read(io.BytesIO(raw))
    if x.ndim==1:x=x[:,None]
    if x.dtype.kind=='u': x=(x.astype(np.float32)-128)/128
    elif x.dtype.kind=='i':x=x.astype(np.float32)/(2.**(x.dtype.itemsize*8-1))
    else:x=x.astype(np.float32)
    x=np.nan_to_num(x,copy=False)
    return sr,x[:,:2]
def mono_link(x):
    # choose channel with more attack energy, rather than cancel anti-phase tops.
    if x.shape[1]==1:return x[:,0]
    return x[:,int(np.argmax(np.mean(x*x,axis=0)))]
def resample(x,sr):
    if sr==SR:return x.astype(np.float32)
    g=math.gcd(sr,SR);return signal.resample_poly(x,SR//g,sr//g).astype(np.float32)
def onsets(x,min_gap_ms=40):
    # Short-hop multiband flux; preserve weak percussion; avoid duplicate clap bursts.
    if len(x)<64:return np.array([0])
    hop=110;nfft=1024
    p=np.pad(x,(nfft//2,nfft//2+hop));fr=np.lib.stride_tricks.sliding_window_view(p,nfft)[::hop]
    z=np.abs(np.fft.rfft(fr*np.hanning(nfft),axis=1));z=np.log1p(30*z)
    flux=np.maximum(np.diff(z,axis=0,prepend=np.zeros((1,z.shape[1]))),0).mean(axis=1)
    if max(flux)<1e-8:return np.array([0])
    base=np.median(flux); peaks,_=signal.find_peaks(flux,height=max(.045*max(flux),base*2.5),distance=max(9,round(min_gap_ms*SR/1000/hop)),prominence=.022*max(flux))
    if flux[0]>.04*max(flux):peaks=np.r_[0,peaks]
    if len(peaks)==0:peaks=np.array([np.argmax(flux)])
    out=[]
    env=np.sqrt(np.convolve(x*x,np.ones(88)/88,'same')+1e-16)
    for k in peaks:
        p=int(k*hop); l=max(0,p-440);r=min(len(x),p+440)
        if r<=l:continue
        ee=env[l:r]; v=ee.max(); threshold=max(v*.13,np.min(ee)+(v-np.min(ee))*.15)
        ix=np.flatnonzero(ee>=threshold); q=l+int(ix[0]) if len(ix) else p
        if out:
            pre=env[max(0,q-660):max(1,q-88)]
            after=env[q:min(len(env),q+660)]
            # A sustained noisy cymbal can create flux peaks without a new hit.
            # Require a meaningful envelope rise or a very salient spectral attack.
            if len(pre) and len(after) and np.max(after)<1.22*(np.median(pre)+1e-8) and flux[k]<.20*max(flux):continue
        if not out or q-out[-1]>=round(min_gap_ms*SR/1000):out.append(q)
    return np.array(out,dtype=int)
def features(x):
    # x: batch, audio normalized only relative to the strongest frame.
    f=np.stack([x[:,s:s+N] for s in STARTS],axis=1)*WIN
    P=(np.abs(np.fft.rfft(f,axis=-1))**2).astype(np.float32)
    total=P.sum(axis=-1); band=P@BM
    peak=np.maximum(total.max(axis=1,keepdims=True),1e-10)
    norm=np.log10(np.maximum(band/(total[:,:,None]+1e-10),1e-7))
    envelope=np.log10(np.maximum(total/peak,1e-7))
    cent=(P@FREQ)/(total+1e-10)/20000.
    flat=np.log10(np.maximum(np.exp(np.log(P+1e-12).mean(-1))/(P.mean(-1)+1e-12),1e-7))
    spec=np.concatenate([norm,envelope[:,:,None],cent[:,:,None],flat[:,:,None]],axis=-1).reshape(len(x),-1)
    env=(x[:,:EB*EWIN].reshape(len(x),EB,EWIN)**2).mean(-1)
    env=np.log10(np.maximum(env/(env.max(axis=1,keepdims=True)+1e-12),1e-7))
    return np.concatenate([spec,env],axis=1).astype(np.float32)
def augment(a,r):
    # Samples remain the sole sound sources. Random small pitch/time, EQ, gain,
    # soft clipping and short reflection; no oscillator / generated noise.
    x=a.copy()
    pitch=2**(r.uniform(-3.2,3.2)/12)
    if r.random()<.80:
        x=np.interp(np.arange(L)*pitch,np.arange(L),x,left=0,right=0).astype(np.float32)
    if r.random()<.85:
        # Tilt and resonant colour via peaking shelves / bandpass blends.
        edge=r.uniform(700,8500); b,aa=signal.butter(1,edge,fs=SR)
        low=signal.lfilter(b,aa,x).astype(np.float32);gain=10**(r.uniform(-7,7)/20)
        x=low+(x-low)*gain
        if r.random()<.35:
            edge2=r.uniform(140,650); b,aa=signal.butter(1,edge2,fs=SR,btype='high'); x=signal.lfilter(b,aa,x).astype(np.float32)
    if r.random()<.50:
        peak=max(np.max(np.abs(x)),1e-8); drive=r.uniform(1,3.5)
        x=np.tanh(x*drive/peak)*peak/drive
    if r.random()<.25:
        delay=int(r.uniform(.008,.045)*SR)
        x[delay:]+=x[:-delay]*r.uniform(.04,.22)
    if r.random()<.35:
        x*=np.exp(-np.arange(L)/SR*r.uniform(0,8)).astype(np.float32)
    if r.random()<.35:
        j=int(r.integers(-160,161))
        if j>0:x=np.r_[np.zeros(j,np.float32),x[:-j]]
        elif j<0:x=np.r_[x[-j:],np.zeros(-j,np.float32)]
    peak=max(np.sqrt(np.mean(x[:min(L,2205)]**2)),1e-6)
    return np.clip(x/peak,-12,12).astype(np.float32)
def main():
    archives=list(map(Path,sys.argv[1:]))
    if not archives:raise SystemExit('Pass both authorized ZIP files explicitly')
    # content-level dedup; use category specificity but flag conflicts instead of
    # training a sample under incompatible labels. Mixed-only examples are audit.
    entries={}; records=[]; raw_count=0;bad=[]
    for p in archives:
        with zipfile.ZipFile(p) as z:
            for i in z.infolist():
                if not i.filename.lower().endswith('.wav') or i.filename.startswith('__MACOSX'):continue
                raw_count+=1;b=z.read(i);h=hashlib.sha256(b).hexdigest();cat=i.filename.split('/')[-2].strip();name=i.filename.split('/')[-1]
                if h not in entries:entries[h]={'raw':b,'cats':set(),'name':name,'files':[]}
                entries[h]['cats'].add(cat);entries[h]['files'].append(name)
    samples=[]; inventory=[]
    for sha,e in entries.items():
        name=e['name']; cats=e['cats']; labs={LABELS[c] for c in cats if c in LABELS}; mixed=bool(cats&MIXED); lowname=name.lower()
        # Multiple specific instruments inside the same file => no isolated label.
        # Generic hat overlapping an explicit open/closed folder is not a contradiction.
        if (0 in labs or 1 in labs) and 2 in labs:labs.remove(2)
        lab=next(iter(labs)) if len(labs)==1 else -1
        obvious=['clap','snare','shaker','conga','bongo','timbal']
        if lab>=0:
            tokens=[v for v in obvious if v in lowname]
            key={3:'shaker',4:'clap',5:'snare',6:'conga',7:'bongo',8:'timbal'}.get(lab)
            if tokens and any(v!=key for v in tokens): # conservative filename cross-label veto
                lab=-1
        if mixed:lab=-1
        sr,x=audio(e['raw']); mono=resample(mono_link(x),sr)
        d=len(x)/sr
        points=onsets(mono,65 if lab in (0,4,5) else 40 if lab in (1,2,6,7,8) else 26)
        # One-shot distinction: file duration <=1.0 and named one-shot or one
        # primary attack; avoid extracting little decay events as new hits.
        short=d<=1.0
        if short:
            env=np.abs(mono);p=int(np.argmax(env));cut=np.flatnonzero(env[:p+1]>.08*max(env.max(),1e-9))
            points=np.array([max(0,int(cut[0])-30) if len(cut) else 0])
        inv={'hash':sha[:16],'categories':sorted(cats),'label':NAMES[lab] if lab>=0 else 'Mixed/ambiguous','seconds':round(d,4),'rate':sr,'channels':x.shape[1],'one_shot_candidate':bool(short),'events':len(points),'group':group(name),'name':name}
        inventory.append(inv)
        if lab<0:continue
        # Extract wave segments from original loop; keep real tail until next
        # candidate attack, then fade 2ms. Use at most 18 diverse hits per file.
        idxs=np.arange(len(points))
        if len(idxs)>18:idxs=np.linspace(0,len(idxs)-1,18).round().astype(int)
        chunks=[]
        for j in idxs:
            a=int(points[j]); end=min(len(mono),a+L)
            if j+1<len(points):end=min(end,int(points[j+1]))
            if end-a<220:continue
            chunk=np.zeros(L,np.float32);chunk[:end-a]=mono[a:end]
            tail=min(80,end-a);chunk[end-a-tail:end-a]*=np.linspace(1,0,tail)
            rms=np.sqrt(np.mean(chunk[:2205]**2))
            if rms<1e-5:continue
            chunk/=rms
            chunks.append(chunk)
        if chunks:samples.append({'c':lab,'group':group(name),'sha':sha[:16],'chunks':chunks,'name':name})
    # Audit is private, not shipped. Inventory includes exact names for user verification.
    (OUT/'inventory.json').write_text(json.dumps(inventory,indent=2))
    print('Inventory',raw_count,len(entries), 'unique; labelled',len(samples),'source files;',sum(len(s['chunks']) for s in samples),'event windows',flush=True)
    byclass=collections.Counter(s['c'] for s in samples)
    # Choose file/pack-held-out split ensuring classes appear in all partitions.
    labels=np.array([s['c'] for s in samples]); groups=np.array([s['group'] for s in samples]); indices=np.arange(len(samples))
    best=None
    for attempt in range(1000):
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.22,random_state=202+attempt).split(indices,labels,groups))
        tr2,va2=next(GroupShuffleSplit(n_splits=1,test_size=.22,random_state=182+attempt).split(tr,labels[tr],groups[tr]))
        train=tr[tr2]; val=tr[va2]
        cnt=np.stack([np.bincount(labels[i],minlength=C) for i in [train,val,te]])
        if np.any(cnt==0):continue
        score=float(np.sum((cnt/np.maximum(cnt.sum(0),1)-np.array([.62,.16,.22])[:,None])**2))
        if best is None or score<best[0]:best=(score,train,val,te,cnt)
    if best is None:raise RuntimeError('No valid leak-free partition; need more independent sources')
    _,train,val,test,cnt=best
    print('Split by pack/group:',cnt.tolist(),flush=True)
    split_index=np.array([0 if i in train else 1 if i in val else 2 for i,s in enumerate(samples) for a in s['chunks']])
    np.savez_compressed(OUT/'bank.npz', waves=np.stack([a for s in samples for a in s['chunks']]),labels=np.array([s['c'] for s in samples for a in s['chunks']]),splits=split_index,files=np.array([i for i,s in enumerate(samples) for a in s['chunks']]),names=np.array([s['name'] for s in samples]))
    if os.environ.get('GROOVE_EXTRACT_ONLY')=='1':return

    def pools(ids):return [[(s['sha'],a) for i in ids for s in [samples[i]] if s['c']==c for a in s['chunks']] for c in range(C)]
    def examples(ids,num,augment_on,seed,mix_fraction):
        r=np.random.default_rng(seed); pool=pools(ids)
        X=[];Y=[]
        # An independently randomized primary class and source event. Mix real
        # events of another class only; low-level overlap can be marked uncertain.
        for start in range(0,num,96):
            m=min(96,num-start);wave=np.zeros((m,L),np.float32);y=np.zeros((m,C),np.float32)
            for i in range(m):
                c=int(r.integers(C));_,a=pool[c][int(r.integers(len(pool[c])))]; u=augment(a,r) if augment_on else a
                wave[i]=u;y[i,c]=1
                if r.random()<mix_fraction:
                    c2=int(r.choice([j for j in range(C) if j!=c]));_,a2=pool[c2][int(r.integers(len(pool[c2])))];v=augment(a2,r) if augment_on else a2
                    g=float(10**(r.uniform(-12,0)/20));offset=int(r.integers(0,512))
                    wave[i,offset:]+=g*v[:L-offset];y[i,c2]=1
            X.append(features(wave));Y.append(y)
        return np.concatenate(X),np.concatenate(Y)
    # Training/validation/test drawn exclusively from different source groups.
    X,Y=examples(train,18000,True,1001,.38);V,VY=examples(val,3000,True,1002,.38);T,TY=examples(test,3600,True,1003,.38)
    mean=X.mean(0);sd=np.maximum(X.std(0),.15);X=(X-mean)/sd;V=(V-mean)/sd;T=(T-mean)/sd
    print('Training real onset classifier 18000 / 3000 / 3600',flush=True)
    clf=MLPClassifier(hidden_layer_sizes=(96,64),activation='relu',solver='adam',alpha=.0006,batch_size=128,learning_rate_init=.0015,random_state=51,warm_start=True,max_iter=1)
    best_score=-1;best_param=None
    warnings.filterwarnings('ignore',category=UserWarning)
    for e in range(28):
        clf.fit(X,Y)
        p=clf.predict_proba(V)
        score=f1_score(VY,p>=.5,average='macro',zero_division=0)
        if score>best_score:best_score=score;best_param=([w.copy() for w in clf.coefs_],[b.copy() for b in clf.intercepts_],e)
        if e%4==0:print('epoch',e+1,'val F1',round(score,4),flush=True)
    clf.coefs_,clf.intercepts_,epoch=best_param
    # Thresholds tuned exclusively using validation and with conservative floor.
    vp=clf.predict_proba(V);thresholds=[]
    for j in range(C):
        options=np.arange(.45,.86,.025)
        fs=[f1_score(VY[:,j],vp[:,j]>=t,zero_division=0) for t in options]
        thresholds.append(float(options[int(np.argmax(fs))]))
    tp=clf.predict_proba(T);pred=tp>=thresholds
    f1=f1_score(TY,pred,average='macro',zero_division=0)
    pr,rec,fs,sup=precision_recall_fscore_support(TY,pred,average=None,zero_division=0)
    # Evaluate *unaltered* audio events from held-out files separately.
    real_X=[];real_Y=[];real_files=[]
    for i in test:
        s=samples[i]
        xx=features(np.array(s['chunks']))
        real_X.append(xx);real_Y.extend([s['c']]*len(xx));real_files.extend([s['sha']]*len(xx))
    rX=(np.concatenate(real_X)-mean)/sd;real_Y=np.array(real_Y)
    rP=clf.predict_proba(rX);rpred=rP.argmax(1);rconfidence=rP.max(1);accept=rconfidence>=np.array(thresholds)[rpred]
    file_correct=[];file_accept=[]
    for sha in set(real_files):
        ii=np.array(real_files)==sha;votes=rP[ii].mean(0);chosen=int(votes.argmax());truth=int(real_Y[ii][0]);file_correct.append(chosen==truth);file_accept.append(votes[chosen]>=thresholds[chosen])
    metrics={'raw_wav':raw_count,'unique_wav':len(entries),'duplicates':raw_count-len(entries),'one_shots_approx':sum(i['one_shot_candidate'] for i in inventory),'loops_approx':sum(not i['one_shot_candidate'] for i in inventory),'labelled_files':len(samples),'mixed_or_ambiguous_unique_files':len(entries)-len(samples),'source_event_windows':sum(len(s['chunks']) for s in samples),'classes':NAMES,'split_source_files':cnt.tolist(),'train_augmented_windows':len(X),'validation_augmented_windows':len(V),'test_augmented_windows':len(T),'best_epoch':int(epoch+1),'heldout_augmented_macro_f1':float(f1),'heldout_augmented_by_class':{n:{'precision':float(pr[i]),'recall':float(rec[i]),'f1':float(fs[i]),'support':int(sup[i]),'threshold':thresholds[i]} for i,n in enumerate(NAMES)},'real_heldout_event_windows':len(real_Y),'real_heldout_event_top1':float(np.mean(rpred==real_Y)),'real_heldout_event_coverage':float(np.mean(accept)),'real_heldout_event_precision_accepted':float(np.mean(rpred[accept]==real_Y[accept])) if accept.any() else 0,'real_heldout_file_majority_top1':float(np.mean(file_correct)),'real_heldout_source_files':len(file_correct),'confusion_real_event':confusion_matrix(real_Y,rpred,labels=np.arange(C)).tolist(),'source_groups':{sp:len(set(groups[ids])) for sp,ids in [('train',train),('validation',val),('test',test)]},'limits':'Folder labels and automatically extracted onsets are weak labels; no manual event-level ground truth for full mixed loops. No independent kick one-shots. No claim of perfect separation.'}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2),flush=True)
    def arr(name,a):
        f=np.asarray(a).ravel()
        return f'inline constexpr float {name}[{len(f)}]={{\n'+',\n'.join(','.join(format(float(v),'.8g')+('f' if '.' in format(float(v),'.8g') or 'e' in format(float(v),'.8g') else '.0f') for v in f[i:i+12]) for i in range(0,len(f),12))+'\n};\n'
    s='// Model trained solely from explicitly authorized real percussion WAVs. No audio stored.\n#pragma once\nnamespace groove { namespace real_model {\n'
    s+=f'inline constexpr int D={D},K=96,J=64,C={C};\n'
    for name,a in [('mean',mean),('scale',sd),('w1',clf.coefs_[0]),('b1',clf.intercepts_[0]),('w2',clf.coefs_[1]),('b2',clf.intercepts_[1]),('w3',clf.coefs_[2]),('b3',clf.intercepts_[2]),('threshold',thresholds)]:s+=arr(name,a)
    s+='}}\n'
    (ROOT/'src'/'RealDrumModel.h').write_text(s)
    # Source bank retained only in scratch to train the real spectral-mask engine,
    # never distributed. group split indices kept for reproducible evaluation.
    # The private bank above already includes file IDs.
    print('Wrote RealDrumModel.h and private bank',flush=True)
if __name__=='__main__':main()
