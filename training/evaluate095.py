"""Portable C++ comparisons on frozen original and controlled-mixture benchmarks."""
import sys,json,subprocess,struct
from pathlib import Path
import numpy as np
from recognition093 import C,NAMES,metrics
base=Path(sys.argv[1]).resolve();out=base/'research095';prev=base/'research094';hist=base/'research093'
K=[6,7,10,16];priority=[0,1,2,3,4,5,6,7,9,10,16]
def run(exe,mode,wavepath,cache):
    if cache.exists():return np.load(cache)
    W=np.load(wavepath,mmap_mode='r');p=subprocess.Popen([str(exe),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE);z=[];n=15 if mode=='--presence' else 17
    for i,w in enumerate(W):
        p.stdin.write(struct.pack('<I',w.shape[1]));p.stdin.write(np.ascontiguousarray(w,dtype='<f4').tobytes());p.stdin.flush();r=p.stdout.read(n*4)
        if len(r)!=n*4:raise RuntimeError('probe closed')
        z.append(np.frombuffer(r,dtype='<f4').copy())
        if i%1000==0:print(mode,wavepath.name,i,flush=True)
    p.stdin.close();p.wait();a=np.stack(z)
    if n==15:
        b=np.zeros((len(a),C),np.float32);b[:,:15]=a;b[:,2]=np.max(a[:,:3],axis=1);b[:,16]=np.maximum(a[:,6],a[:,7]);a=b
    np.save(cache,a);return a
m=np.load(out/'model.npz');bt=np.r_[np.fromstring(subprocess.check_output([str(prev/'groove_cli094'),'--thresholds']).decode(),sep=' '),.5,.5];t4=np.load(prev/'transfer_model.npz')['threshold'];t5=t4.copy();t5[K]=m['threshold'];ts=[bt,t4,t5]
names=['0.9.2','0.9.4','0.9.5 research']
keys=[('newtest',out/'waves3.npy',out/'data3.npz',None,None),('original',out/'original_waves3.npy',out/'original3.npz',None,None),
      ('oldtest',hist/'waves3.npy',hist/'data3.npz',prev/'oldtest_092.npy',prev/'oldtest_094.npy'),('094test',prev/'waves3.npy',prev/'data3.npz',prev/'newtest_092.npy',prev/'newtest_094.npy'),
      ('094original',prev/'original_waves.npy',prev/'original_test.npz',prev/'original_092.npy',prev/'original_094.npy')]
res={'audit':json.load(open(out/'audit.json')),'selection':json.load(open(out/'selection.json')),'results':{},'parity':{}}
for key,w,d,p2,p4 in keys:
    ps=[np.load(p2) if p2 else run(prev/'groove_cli094','--presence',w,out/f'{key}_092.npy'),np.load(p4) if p4 else run(prev/'groove_cli094','--094',w,out/f'{key}_094.npy'),run(out/'groove_cli095','--095',w,out/f'{key}_095.npy')]
    D=np.load(d);Y=D['Y'];M=D['M'];active=[k for k in priority if np.sum(Y[:,k]*M[:,k])>=3]
    R={name:metrics(Y,p,M,t,active) for name,p,t in zip(names,ps,ts)}
    untouched=[k for k in range(C) if k not in K]
    R['untouched_score_max_abs_diff_094_095']=float(np.max(abs(ps[1][:,untouched]-ps[2][:,untouched])))
    if R['untouched_score_max_abs_diff_094_095']>1e-6:raise RuntimeError('non-target outputs changed')
    if 'mix' in D:
        mask=D['mix']==1
        R['overlap']={name:metrics(Y[mask],p[mask],M[mask],t,[k for k in K if np.sum(Y[mask,k]*M[mask,k])>=3]) for name,p,t in zip(names,ps,ts)}
    if 'A' in D:
        R['processed']={}
        for effect in ('lowpass','highpass','saturation','reverb','delay','pitch'):
            idx=['dry','lowpass','highpass','saturation','reverb','delay','pitch'].index(effect);ok=D['A']==idx;act=[k for k in K if np.sum(Y[ok,k]*M[ok,k])>=3]
            if act:R['processed'][effect]={name:metrics(Y[ok],p[ok],M[ok],t,act) for name,p,t in zip(names,ps,ts)}
    R['cross_hand_confusion']={}
    for name,p,t in zip(names,ps,ts):
        b=(Y[:,7]>0)&(Y[:,6]==0)&(M[:,6]>0);c=(Y[:,6]>0)&(Y[:,7]==0)&(M[:,7]>0)
        R['cross_hand_confusion'][name]={'bongo_labeled_no_conga_n':int(b.sum()),'conga_false_flag_rate':float(np.mean(p[b,6]>=t[6])) if b.any() else None,'conga_labeled_no_bongo_n':int(c.sum()),'bongo_false_flag_rate':float(np.mean(p[c,7]>=t[7])) if c.any() else None}
    if (out/f'{key}_python.npy').exists():res['parity'][key]=float(np.mean(abs(ps[2][:,K]-np.load(out/f'{key}_python.npy'))))
    res['results'][key]=R
    print(key,{n:{k:round(v['f1'],4) for k,v in R[n]['classes'].items() if k in [NAMES[i] for i in K]} for n in names},flush=True)
res['notes']='All benchmark scores are classification F1 on onset windows. Controlled mixtures use real source audio with augmentation, source-level weak labels, held-out split. Dry original one-shots are not processed; non-target context includes historical sources. New bank has source-family within-bank holdout, not independent manufacturer. Historical diagnostics reused and prior models may have seen historical recordings. No true annotation of original mixed loops, onset recall, instrument extraction or real-world removal validation. Non-target outputs exactly unchanged relative to experimental 0.9.4. Default installed 0.9.2 unchanged.'
json.dump(res,open(out/'compiled_metrics.json','w'),indent=2)
print('COMPLETE',flush=True)
