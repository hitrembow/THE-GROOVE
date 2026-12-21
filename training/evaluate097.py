"""Compiled comparison, candidate frozen BEFORE reading reserved test sets."""
import json,sys,struct,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
from scipy import signal
from handdrum096 import stats,match,frames,SR
def cli(exe,mode):return subprocess.Popen([str(exe),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def ask(p,w,kind='<u4'):
    p.stdin.write(struct.pack('<I',w.shape[1]));p.stdin.write(np.asarray(w,dtype='<f4').tobytes());p.stdin.flush()
    b=p.stdout.read(4)
    if len(b)!=4:raise RuntimeError('probe closed')
    n=struct.unpack('<I',b)[0];return np.frombuffer(p.stdout.read(n*4),dtype=kind)
def bench(exe,folder,prefix,key):
    w=np.load(folder/f'{prefix}waves3.npz');g=json.load(open(folder/f'{prefix}truth3.json'))
    results={};errors={};counts={}
    ps=[cli(exe,m) for m in ['--096','--097']]
    for i,(ref,m) in enumerate(zip(g['truth'],g['meta'])):
        a=w[str(i)];pred=[ask(p,a) for p in ps]
        label=m.get('kind','native_proxy' if m['weak'] else 'controlled')
        if label=='negative':label='controlled'
        categories=[label]+(['no_hand'] if not ref else [])
        for c in categories:
            if c not in results:results[c]=np.zeros((2,3),np.int64);errors[c]=[[],[]];counts[c]=0
            counts[c]+=1
            for j,p in enumerate(pred):
                v,e=match(p,ref);results[c][j]+=v;errors[c][j].extend(e)
        if i%20==0:print(key,i,'/',len(g['truth']),flush=True)
    for p in ps:p.stdin.close();p.wait()
    return {c:{'files':counts[c],**{k:stats(results[c][j],errors[c][j]) for j,k in enumerate(['096','097'])}} for c in results}
def original_bench(exe,base):
    prev=base/'research095';w=np.load(prev/'original_waves3.npy',mmap_mode='r');ds=np.load(prev/'original3.npz');ps=[cli(exe,m) for m in ['--096','--097']]
    totals=np.zeros((2,3),np.int64);err=[[],[]];neg=np.zeros((2,3),np.int64);pos=np.zeros((2,3),np.int64)
    for a,y in zip(w,ds['Y']):
        ref=[0] if y[16]>0 else []
        for j,p in enumerate(ps):
            v,e=match(ask(p,a),ref);totals[j]+=v;err[j].extend(e)
            if ref:pos[j]+=v
            else:neg[j]+=v
    for p in ps:p.stdin.close();p.wait()
    return {'files':len(w),'family':{k:stats(totals[j],err[j]) for j,k in enumerate(['096','097'])},'no_hand':{k:stats(neg[j]) for j,k in enumerate(['096','097'])}}
def parity(exe,base,out):
    d=np.load(out/'waves3.npz');m=np.load(out/'model_final.npz');p=cli(exe,'--097-scores');errs=[]
    for i in range(6):
        a=d[str(i)];x=np.clip((frames(a)-m['mean'])/m['scale'],-20,20)
        q=expit((np.maximum(0,np.maximum(0,x@m['w1']+m['b1'])@m['w2']+m['b2'])@m['w3']+m['b3']).ravel());r=ask(p,a,'<f4');errs.append(float(np.mean(abs(q-r))))
    p.stdin.close();p.wait()
    old=base/'research096';w=np.load(old/'waves3.npz');g=json.load(open(old/'truth3.json'));rates={}
    for sr in [44100,48000,96000]:
        p=cli(exe,'--097' if sr==44100 else '--097-48' if sr==48000 else '--097-96');tot=np.zeros(3,np.int64);er=[]
        for i in range(12):
            a=w[str(i)];ref=g['truth'][i];b=a if sr==44100 else signal.resample_poly(a,sr//np.gcd(sr,44100),44100//np.gcd(sr,44100),axis=-1).astype(np.float32)
            pr=ask(p,b).astype(np.float64)*44100/sr;v,e=match(np.round(pr).astype(int),ref);tot+=v;er.extend(e)
        p.stdin.close();p.wait();rates[str(sr)]=stats(tot,er)
    return {'cpp_python_mean_abs':float(np.mean(errs)),'sample_rate_12_same_controlled_loops':rates}
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=base/'research097';exe=out/'groove_cli097';old=base/'research096'
    with ThreadPoolExecutor(max_workers=4) as e:
        tasks={'old_fresh':e.submit(bench,exe,old,'','old_fresh'),'old_native':e.submit(bench,exe,old,'native_','old_native'),'new_akete':e.submit(bench,exe,out,'','new_akete'),'originals':e.submit(original_bench,exe,base)}
        res={k:v.result() for k,v in tasks.items()}
    res['parity']=parity(exe,base,out)
    json.dump(res,open(out/'compiled_metrics.json','w'),indent=2)
    print(json.dumps(res,indent=2),flush=True)
