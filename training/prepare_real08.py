"""Private authorized real audio only; source-aware extraction/audit for 0.8.
No generated drum sounds. ZIPs and event banks must not be published.
"""
import sys,io,zipfile,hashlib,collections,re,json,math,warnings
from pathlib import Path
import numpy as np
from scipy import signal
from train_real import audio,mono_link,resample,onsets,group,features,SR,L
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'training'/'real08_private'; OUT.mkdir(exist_ok=True)
NAMES=['OpenHat','ClosedHat','HiHat','Shaker','Clap','Snare','Conga','Bongo','Timbale','Kick','Tom','Crash','Rimshot','Clave','Cowbell']
C=len(NAMES); W=26460  # 600 ms, preserve tails for mask training
LABELS={'OPEN HATS':0,'OPEN HAT':0,'CLOSED HATS':1,'CLOSED HAT':1,'HI HATS':2,'SHAKERS':3,'SHAKER':3,'SHAKERS HOUSE':3,'SHAKERS (NOT HOUSE)':3,'CLAPS':4,'CLAP':4,'SNARES':5,'SNARE':5,'CONGAS':6,'CONGA':6,'BONGOS':7,'TIMBALES':8,'KICK':9,'TOM':10,'CRASH':11,'RIM SHOT':12,'RIMSHOT':12,'CLAVE':13,'COWBELL':14}
MIXED={'MIXED LOOPS','MINIMAL HOUSE','DISCO','UK GARAGE','AFRO : TRIBAL','FUNKY HOUSE','HOUSE','TECH HOUSE'}
NEW={'808 SAMPLES.zip','909 SAMPLES.zip','BONGOS AND CONGAS DATA 2.zip','BONGOS SAMPLES DATA 2.zip'}
def label(path,archive):
    cat=path.split('/')[-2].strip().upper()
    if archive=='BONGOS SAMPLES DATA 2.zip':return 7
    return LABELS.get(cat,-1)
def pack(name,arc):
    if arc in ('808 SAMPLES.zip','909 SAMPLES.zip'):return 'samplemagic_'+arc[:3]
    if arc=='BONGOS AND CONGAS DATA 2.zip':return 'hl_hp'
    if arc=='BONGOS SAMPLES DATA 2.zip':return 'bongos_bpm_collection'
    return group(name)
def classify_data(paths):
    # Decode every WAV, fingerprint audio independently of container metadata.
    entries={}; inv=[];raw=0;bad=[]
    for path in paths:
        arc=path.name
        print('Reading',arc,flush=True)
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if not n.lower().endswith('.wav') or n.startswith('__MACOSX'):continue
                raw+=1
                try:sr,x=audio(z.read(n))
                except Exception as e:bad.append([arc,n,str(e)]);continue
                h=hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()+str(sr).encode()).hexdigest()
                info={'archive':arc,'name':n.rsplit('/',1)[-1],'path':n,'class_id':label(n,arc),'pack':pack(n.rsplit('/',1)[-1],arc)}
                if h in entries:entries[h]['infos'].append(info);continue
                # Avoid keeping many GB of PCM resident. Keep only zip references.
                entries[h]={'infos':[info],'sr':sr,'samples':len(x),'channels':x.shape[1]}
    print('raw',raw,'decoded unique exact PCM',len(entries),'decode errors',len(bad),flush=True)
    byarc={p.name:zipfile.ZipFile(p) for p in paths}
    all_w=[];all_labels=[];all_files=[];files=[]; groups=[]
    for j,(h,e) in enumerate(entries.items()):
        infos=e['infos'];a=infos[0];labs={i['class_id'] for i in infos}
        if (0 in labs or 1 in labs) and 2 in labs:labs.remove(2)
        lab=next(iter(labs)) if len(labs)==1 else -1
        if -1 in labs:lab=-1
        tokens=[v for v in ['clap','snare','shaker','conga','bongo','timbal'] if v in a['name'].lower()]
        key={3:'shaker',4:'clap',5:'snare',6:'conga',7:'bongo',8:'timbal'}.get(lab)
        if lab>=0 and a['archive'] not in NEW and tokens and any(v!=key for v in tokens):lab=-1
        sr,x=audio(byarc[a['archive']].read(a['path']));mono=resample(mono_link(x),sr)
        d=len(x)/sr
        oneshot=a['archive'] in ('808 SAMPLES.zip','909 SAMPLES.zip') or d<=1.
        absx=np.abs(mono); peak=max(1e-10,float(absx.max())) if len(absx) else 0
        rms=float(np.sqrt(np.mean(mono**2))) if len(mono) else 0
        if oneshot and peak>1e-8:
            env=np.sqrt(np.convolve(mono**2,np.ones(88)/88,'same')+1e-12)
            idx=np.flatnonzero(env>=env.max()*.055); start=max(0,int(idx[0])-40) if len(idx) else 0
            points=np.array([start])
            end=int(np.flatnonzero(env>=env.max()*.10)[-1]) if np.any(env>=env.max()*.10) else start
            decay_ms=1000*(end-start)/SR
        else:
            points=onsets(mono,65 if lab in (0,4,5,11) else 40 if lab in (1,2,6,7,8,9,10,12,13,14) else 26)
            decay_ms=None
        # Aggregate spectral signature from initial real attack; no waveform synthesis.
        q=int(points[0]) if len(points) else 0
        attack=mono[q:q+4096];P=np.abs(np.fft.rfft(np.pad(attack,(0,max(0,4096-len(attack))))*np.hanning(4096)))**2
        freq=np.fft.rfftfreq(4096,1/SR);power=max(1e-12,P.sum());centroid=float((P*freq).sum()/power);peak_hz=float(freq[np.argmax(P)])
        low=float(P[freq<160].sum()/power); high=float(P[freq>=5000].sum()/power)
        row={'sha256_pcm':h,'archives':sorted({i['archive'] for i in infos}),'name':a['name'],'label':NAMES[lab] if lab>=0 else 'Mixed/ambiguous','pack':a['pack'],'seconds':round(d,4),'sample_rate':sr,'channels':x.shape[1],'one_shot':oneshot,'peak_dbfs':round(float(20*np.log10(peak+1e-10)),2),'rms_dbfs':round(float(20*np.log10(rms+1e-10)),2),'decay_20db_ms':None if decay_ms is None else round(decay_ms,2),'centroid_hz':round(centroid,1),'peak_hz':round(peak_hz,1),'energy_under_160hz':round(low,5),'energy_above_5000hz':round(high,5),'onset_candidates':len(points),'occurrences':len(infos)}
        inv.append(row)
        if lab<0 or peak<1e-7:continue
        # Longer loop event windows remain weakly labeled. Preserve 600 ms for
        # isolated sources. Cut same-family loop hits at next observed attack.
        max_hits=10 if a['archive'] in NEW and not oneshot else 18
        chosen=np.arange(len(points))
        if len(chosen)>max_hits:chosen=np.unique(np.linspace(0,len(points)-1,max_hits).round().astype(int))
        chunks=[]
        for k in chosen:
            start=int(points[k]);end=min(len(mono),start+W)
            if not oneshot and k+1<len(points):end=min(end,int(points[k+1]))
            if end-start<100:continue
            chunk=np.zeros(W,np.float32);chunk[:end-start]=mono[start:end]
            tail=min(80,end-start);chunk[end-start-tail:end-start]*=np.linspace(1.,0.,tail)
            norm=np.sqrt(np.mean(chunk[:2205]**2))
            if norm<1e-5:continue
            chunk/=norm; chunks.append(chunk)
        if chunks:
            fid=len(files);files.append(row);groups.append(a['pack']);all_w.extend(chunks);all_labels.extend([lab]*len(chunks));all_files.extend([fid]*len(chunks))
        if j%100==0:print('Analyzed',j+1,'/',len(entries),'events',len(all_w),flush=True)
    for z in byarc.values():z.close()
    # Split by pack for older examples and the two large acoustic-loop collections.
    # The single licensed machine collection has only two devices. Reserve
    # actual whole machine recordings within device/category before augmentation,
    # grouped by high waveform correlation (gain-invariant). No broad
    # cross-library generalization claim for those classes.
    classes=np.array([NAMES.index(f['label']) for f in files]);af=np.array(all_files); waves=np.stack(all_w)
    recs=np.zeros((len(files),L),np.float32)
    for i in range(len(files)):recs[i]=waves[np.flatnonzero(af==i)[0],:L]
    rng=np.random.default_rng(1081); split=np.zeros(len(files),int)
    machine=np.array([g.startswith('samplemagic_') for g in groups])
    # Dedup near-identical recordings via cosine similarity of attack waveform
    # aligned to max envelope; union high-correlation pairs within device/class.
    cluster_count=0; machine_cluster=[]
    for g in sorted(set(groups)):
        if not g.startswith('samplemagic_'):continue
        for c in range(C):
            ids=np.flatnonzero((np.array(groups)==g)&(classes==c))
            if not len(ids):continue
            clusters=[]
            for fid in ids:
                u=recs[fid,:8820:4];u=u/(np.linalg.norm(u)+1e-9)
                linked=False
                for cl in clusters:
                    v=recs[cl[0],:8820:4];v=v/(np.linalg.norm(v)+1e-9)
                    if abs(float(np.dot(u,v)))>.975:cl.append(fid);linked=True;break
                if not linked:clusters.append([fid])
            rng.shuffle(clusters);n=len(clusters);cluster_count+=n
            for k,cl in enumerate(clusters):
                sp=2 if n>=3 and k==0 else 1 if n>=5 and k==1 else 0
                if n>=8 and k>=2 and k<round(n*.22)+1:sp=2
                split[cl]=sp
                machine_cluster.append({'device':g,'class':NAMES[c],'files':len(cl),'split':int(sp)})
    # Hold the big newer acoustic collection as one source-group; reserve the
    # independent alternative bongo collection entirely for testing, ensuring
    # training has the whole HL source group. Other packs are assigned jointly.
    acoustic=np.flatnonzero(~machine);gg=np.array(groups)
    fixed_train=gg=='hl_hp';fixed_test=gg=='bongos_bpm_collection'
    remaining=sorted(set(gg[acoustic])-{'hl_hp','bongos_bpm_collection'})
    old=np.flatnonzero(~machine&~fixed_train&~fixed_test)
    best=None
    for _ in range(750):
        order=rng.permutation(remaining);a=set(order[:max(1,int(len(order)*.18))]);b=set(order[max(1,int(len(order)*.18)):max(2,int(len(order)*.38))])
        trial=split.copy();trial[fixed_train]=0;trial[fixed_test]=2
        trial[old]=[1 if gg[k] in a else 2 if gg[k] in b else 0 for k in old]
        counts=np.array([np.bincount(classes[trial==s],minlength=C) for s in range(3)])
        relevant=np.arange(9)
        missing=np.sum(counts[:,relevant]==0)
        # Old groups balanced independently (large same-pack additions don't
        # dominate choosing the split).
        co=np.array([np.bincount(classes[old[trial[old]==s]],minlength=C) for s in range(3)])[:,:9]
        frac=co/np.maximum(co.sum(0),1);score=10*missing+np.sum((frac-np.array([.62,.18,.20])[:,None])**2)
        if best is None or score<best[0]:best=(score,trial,counts)
    _,split,cnt=best
    for i,f in enumerate(files):f['split']=['train','validation','test'][split[i]]
    (OUT/'inventory.json').write_text(json.dumps(inv,indent=2))
    (OUT/'files.json').write_text(json.dumps(files,indent=2))
    metrics={'raw_wav':raw,'unique_pcm':len(inv),'duplicates':raw-len(inv)-len(bad),'decode_errors':bad,'classes':NAMES,'one_shot':sum(r['one_shot'] for r in inv),'loop':sum(not r['one_shot'] for r in inv),'labelled_files':len(files),'events':len(waves),'source_files_by_class_split':cnt.tolist(),'machine_correlation_clusters':cluster_count,'notes':'Acoustic source packs disjoint; machine model holdout by recording/correlation cluster within same commercial collection. Single-source classes cannot be independently validated. Weak file labels and automatic onset boundaries.'}
    (OUT/'audit_metrics.json').write_text(json.dumps(metrics,indent=2))
    np.save(OUT/'waves.npy',waves);np.savez(OUT/'index.npz',labels=np.array(all_labels),files=af,splits=split[af],names=np.array([f['name'] for f in files]),groups=np.array(groups))
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':classify_data(list(map(Path,sys.argv[1:])))
