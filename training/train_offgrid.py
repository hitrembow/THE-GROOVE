"""OFFGRID original procedural corpus and compact dual-head spectral network.
No downloaded/third-party recordings or weights are used. Training split is
by independently generated source hit, *before* any augmentation or mixtures.
CPU-only, reproducible; output embeds numeric model weights, not audio.
"""
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
import json, os, time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'training'/'output'
OUT.mkdir(exist_ok=True)
SR=44100; N=2048; H=512; B=24; C=8
NAMES=['Kick','HiHat','Shaker','Conga','Bongo','Timbale','Clap','Other']
rng=np.random.default_rng(20261220)
edges=np.geomspace(35,22050,B+1)
bins=np.clip(np.searchsorted(edges,np.arange(N//2+1)*SR/N,side='right')-1,0,B-1)
win=np.hanning(N).astype(np.float32)
M=np.eye(B,dtype=np.float32)[bins]
t=np.arange(int(SR*.5),dtype=np.float32)/SR

def colored_noise(r,low,high):
    n=r.standard_normal(t.size).astype(np.float32)
    return signal.sosfilt(signal.butter(2,[max(25,low),min(21000,high)],btype='bandpass',fs=SR,output='sos'),n)
def env(t,atk,dec):
    return np.minimum(1,t/max(.0001,atk))*np.exp(-t/dec)
def synth(k,r):
    # Random oscillator/resonator and noise parameters; no sampled drum sources.
    phase=r.uniform(0,2*np.pi)
    if k==0:
        f=r.uniform(39,93); glide=r.uniform(35,190); tc=r.uniform(.006,.036)
        ph=2*np.pi*(f*t+glide*tc*(1-np.exp(-t/tc)))+phase
        body=(np.sin(ph)+r.uniform(0,.27)*np.sin(2*ph+.2))*env(t,r.uniform(.0005,.003),r.uniform(.035,.145))
        click=colored_noise(r,1600,13000)*env(t,.0003,r.uniform(.0015,.008))*r.uniform(.025,.25)
        x=body+click
    elif k==1:
        f0=r.uniform(190,490)
        metal=sum(np.sign(np.sin(2*np.pi*f0*v*t+r.uniform(0,6.28))) for v in [1,1.31,1.79,2.13,2.39,2.87])/6
        metal=signal.sosfilt(signal.butter(2,r.uniform(4900,9300),btype='highpass',fs=SR,output='sos'),metal)
        decay=r.choice([r.uniform(.011,.043),r.uniform(.07,.20)])
        x=(metal*r.uniform(.22,.75)+colored_noise(r,r.uniform(4200,7600),r.uniform(13000,21000))*r.uniform(.15,.55))*env(t,r.uniform(.0004,.0025),decay)
    elif k==2:
        # Many individually randomized grains imitate beads sliding and colliding.
        x=np.zeros_like(t); noise=colored_noise(r,r.uniform(1200,4800),r.uniform(12500,21000))
        for st in np.sort(r.uniform(0,r.uniform(.03,.13),r.integers(6,22))):
            q=np.maximum(t-st,0); x+=noise*np.where(t>=st,env(q,r.uniform(.001,.008),r.uniform(.004,.023)),0)*r.uniform(.2,1)
        x*=np.exp(-t/r.uniform(.09,.20))
    elif k in (3,4,5):
        f=r.uniform(140,310) if k==3 else r.uniform(260,620) if k==4 else r.uniform(390,980)
        decay=r.uniform(.035,.12) if k==3 else r.uniform(.022,.082) if k==4 else r.uniform(.026,.106)
        ratios=([1,1.51,2.07,2.65,3.8] if k in (3,4) else [1,1.68,2.53,3.28,4.7,6.3])
        x=np.zeros_like(t,dtype=np.float64)
        for j,v in enumerate(ratios):
            amp=(1/(j+1)**r.uniform(.65,1.2))*r.uniform(.45,1.0)
            gl=r.uniform(.0,.08)*f
            ph=2*np.pi*(f*v*t+gl*.016*(1-np.exp(-t/.016)))+r.uniform(0,6.28)
            x+=amp*np.sin(ph)*env(t,r.uniform(.0006,.002),decay/(1+j*.35))
        x+=colored_noise(r,500,13000)*env(t,.0005,r.uniform(.002,.021))*r.uniform(.05,.4)
    elif k==6:
        x=np.zeros_like(t,dtype=np.float64); sound=colored_noise(r,r.uniform(430,1500),r.uniform(5000,13500))
        if r.random()<.30:
            # Hybrid snare: short pitched shell and noisy wire tail.
            f=r.uniform(145,260);x+=np.sin(2*np.pi*f*t)*env(t,.0007,r.uniform(.02,.07))*r.uniform(.25,.55)
            x+=sound*env(t,.001,r.uniform(.035,.10))
        else:
            for st in np.r_[0,np.cumsum(r.uniform(.006,.015,r.integers(2,5)))]:
                q=np.maximum(t-st,0);x+=sound*np.where(t>=st,env(q,r.uniform(.0008,.003),r.uniform(.010,.028)),0)*r.uniform(.45,1)
            x+=sound*env(t,.002,r.uniform(.04,.115))*r.uniform(.15,.4)
    else:
        typ=r.integers(0,5)
        if typ==0: # bass / pitched content: negative control for kick
            f=r.uniform(40,180)
            x=sum(np.sin(2*np.pi*f*j*t+phase)/j**r.uniform(.8,2) for j in range(1,6))*env(t,r.uniform(.008,.04),r.uniform(.13,.5))
        elif typ==1: # cymbal / noisy fx
            x=colored_noise(r,r.uniform(300,6000),r.uniform(8000,21000))*env(t,r.uniform(.008,.055),r.uniform(.09,.32))
        elif typ==2: # pitch-stable stab / keys
            f=r.uniform(170,680)
            x=sum(np.sin(2*np.pi*f*j*t+phase)/j for j in range(1,4))*env(t,.005,r.uniform(.08,.25))
        elif typ==3: # rim / clave-like sound
            f=r.uniform(1000,2600);x=np.sin(2*np.pi*f*t)*env(t,.0004,r.uniform(.003,.018))
        else: # ambience / reverb tail
            x=colored_noise(r,r.uniform(60,900),r.uniform(3000,16000))*env(t,.025,r.uniform(.10,.30))
    # source variation in tone, saturation, onset, duration, level.
    drive=r.uniform(.7,2.5); x=np.tanh(drive*x)
    x=signal.sosfilt(signal.butter(1,r.uniform(7400,21000),fs=SR,output='sos'),x)
    x*=np.minimum(1,(t[-1]-t)/.012)
    x=x/(np.max(np.abs(x))+1e-8)*r.uniform(.55,.95)
    return x.astype(np.float32)
print('Generating 2,048 independent original source hits (8 classes × 256)...',flush=True)
bank=np.stack([[synth(k,np.random.default_rng(20261220+k*100000+j)) for j in range(256)] for k in range(C)])
# train/validation/test use distinct original parameter seeds.
splits={'train':(0,192),'validation':(192,224),'test':(224,256)}
# precompute spectral band energy in 3 neighbouring windows, aligned to random time offsets
def examples(count,split):
    lo,hi=splits[split]; X=np.empty((count,B*3),np.float32);P=np.empty((count,C),np.float32);Y=np.empty((count,B,C),np.float32);W=np.empty((count,B),np.float32)
    for start in range(0,count,128):
        m=min(128,count-start)
        a=np.zeros((m,C,N+2*H),np.float32)
        active=rng.choice([1,2,3],size=m,p=[.35,.47,.18])
        for i in range(m):
            for k in rng.choice(C,size=active[i],replace=False):
                wav=bank[k,rng.integers(lo,hi)]
                # some hits begin after the first frame; others are decaying.
                pos=int(rng.choice([rng.integers(-int(.15*SR),-600),rng.integers(-600,900)],p=[.35,.65]))
                left=max(0,pos);end=min(a.shape[-1],pos+len(wav))
                if end<=left:continue
                g=10**rng.uniform(-1.0,.0)
                a[i,k,left:end]=wav[left-pos:end-pos]*g
        frames=np.stack([a[...,u*H:u*H+N]*win for u in range(3)],axis=2)
        F=np.fft.rfft(frames,axis=-1).astype(np.complex64)
        mix=F.sum(axis=1)
        bp=(np.abs(mix)**2) @ M
        total=bp.sum(axis=-1,keepdims=True)
        features=np.log(np.maximum(bp/(total+1e-12),1e-7)).reshape(m,-1)
        # Exact source energies are the supervision targets.
        pow=(np.abs(F[:,:,1,:])**2)@M
        e=pow.sum(axis=-1);tot=e.sum(axis=1,keepdims=True)
        mask=pow.transpose(0,2,1)/(pow.sum(axis=1)[:,:,None]+1.e-12)
        weight=np.sqrt(pow.sum(axis=1));weight/=weight.sum(axis=1,keepdims=True)+1e-12
        W[start:start+m]=weight
        P[start:start+m]=(e>np.maximum(tot*.065,.002)).astype(np.float32)
        X[start:start+m]=features;Y[start:start+m]=mask
    return X,P,Y,W
print('Creating labelled clean and overlapping training examples...',flush=True)
tr=examples(48000,'train'); va=examples(6000,'validation'); te=examples(6000,'test')
mu=tr[0].mean(axis=0);sd=np.maximum(tr[0].std(axis=0),.35)
# one compact MLP with independent multilabel head + per-band softmax masks
R=np.random.default_rng(610);D=B*3; K=96; J=64; O=C+B*C
params=[(R.standard_normal((D,K))*np.sqrt(2/D)).astype(np.float32),np.zeros(K,np.float32),
        (R.standard_normal((K,J))*np.sqrt(2/K)).astype(np.float32),np.zeros(J,np.float32),
        (R.standard_normal((J,O))*np.sqrt(1/J)).astype(np.float32),np.zeros(O,np.float32)]
def forward(x):
    z=(x-mu)/sd; h=np.maximum(z@params[0]+params[1],0);h2=np.maximum(h@params[2]+params[3],0)
    logits=h2@params[4]+params[5]
    p=1/(1+np.exp(-np.clip(logits[:,:C],-18,18)))
    mag=logits[:,C:].reshape(-1,B,C);mag-=mag.max(axis=-1,keepdims=True)
    mask=np.exp(mag);mask/=mask.sum(axis=-1,keepdims=True)
    return z,h,h2,p,mask
def measure(data):
    _,_,_,p,m=forward(data[0]);y=data[1]>0.5
    pred=p>.55;tp=(pred&y).sum(axis=0);fp=(pred&~y).sum(axis=0);fn=(~pred&y).sum(axis=0)
    f1=2*tp/(2*tp+fp+fn+1e-9);prec=tp/(tp+fp+1e-9);rec=tp/(tp+fn+1e-9)
    loss=float(-(data[2]*np.log(m+1e-8)*data[3][:,:,None]).sum(axis=(1,2)).mean())
    return {'macro_f1':float(f1.mean()),'precision':prec.tolist(),'recall':rec.tolist(),'per_class_f1':f1.tolist(),'mask_cross_entropy':loss}
a=[np.zeros_like(p) for p in params];b=[np.zeros_like(p) for p in params];step=0;best=None
print('Training CPU neural recognition + source-mask heads...',flush=True)
for ep in range(12):
    order=R.permutation(len(tr[0]))
    for i in range(0,len(order),256):
        idx=order[i:i+256]; x,y,m,w=[q[idx] for q in tr];z,h,h2,p,mask=forward(x)
        delta=np.concatenate([.8*(p-y)/C, ((mask-m)*w[:,:,None]).reshape(-1,B*C)],axis=1)/len(idx)
        dh2=(delta@params[4].T)*(h2>0);dh=(dh2@params[2].T)*(h>0)
        grads=[z.T@dh,dh.sum(0),h.T@dh2,dh2.sum(0),h2.T@delta,delta.sum(0)]
        step+=1
        for j,g in enumerate(grads):
            a[j]=.9*a[j]+.1*g;b[j]=.999*b[j]+.001*g*g
            params[j]-=.0009*(a[j]/(1-.9**step))/(np.sqrt(b[j]/(1-.999**step))+1.e-8)
    q=measure(va);print('epoch',ep+1,'validation F1',round(q['macro_f1'],4),'mask CE',round(q['mask_cross_entropy'],4),flush=True)
    score=q['macro_f1']-.18*q['mask_cross_entropy']
    if best is None or score>best[0]:best=(score,[p.copy() for p in params],ep+1)
params=best[1]
metrics={'origin':'All 2048 source sounds synthesized by this script; no external samples or pretrained weights','classes':NAMES,'source_hits':2048,'source_split':[1536,256,256],'examples':{'train':48000,'validation':6000,'test':6000},'sample_rate':SR,'fft':N,'hop':H,'bands':B,'best_epoch':best[2],'test':measure(te),'domain':'procedural synthetic validation only; not a real-world performance claim'}
# test of held-out two-bar mixture via exact STFT overlap-add masks
def heldout_loop(seed):
    r=np.random.default_rng(seed);bpm=128; unit=SR*60/bpm/4;size=round(unit*32);stems=np.zeros((C,size),np.float32)
    for j in range(32):
        for k, condition in [(0,j%4==0),(6,j%8==4),(1,j%4==2),(2,j%2==1),(3,j%8 in (3,7)),(4,j%8==6),(5,j%16==11),(7,j%4==0)]:
            if not condition:continue
            pos=max(0,int(j*unit+r.uniform(-.02,.02)*SR*(k not in (0,6))))
            v=bank[k,r.integers(224,256)];l=min(len(v),size-pos);stems[k,pos:pos+l]+=v[:l]*r.uniform(.15,.32)
    mix=stems.sum(0);pad=np.pad(mix,(N//2,N//2+H))
    fr=np.lib.stride_tricks.sliding_window_view(pad,N)[::H]
    spec=np.fft.rfft(fr*win,axis=-1);bp=(abs(spec)**2)@M
    feat=np.log(np.maximum(bp/(bp.sum(1,keepdims=True)+1e-12),1e-7))
    f=np.c_[feat[np.maximum(0,np.arange(len(feat))-1)],feat,feat[np.minimum(len(feat)-1,np.arange(len(feat))+1)]].astype(np.float32)
    _,_,_,p,m=forward(f)
    estimate=np.zeros((C,len(pad)));norm=np.zeros(len(pad))
    for j in range(len(spec)):
        bands=m[j,bins,:].T
        pred=np.fft.irfft(spec[j][None,:]*bands,n=N,axis=-1)*win
        estimate[:,j*H:j*H+N]+=pred;norm[j*H:j*H+N]+=win**2
    estimate=estimate[:,N//2:N//2+size]/np.maximum(norm[N//2:N//2+size],1e-8)
    err=estimate-stems
    score=10*np.log10((stems**2).sum(1)/((err**2).sum(1)+1e-9))
    return stems,mix,estimate,score
scores=[]
for seed in range(8):
    stems,mix,est,score=heldout_loop(seed+9876);scores.append(score)
    if seed==0:
        def save(name,x):
            wavfile.write(OUT/name,SR,np.clip(x,-1,1).astype(np.float32))
        save('original_mixed.wav',mix);save('reference_no_kick_clap.wav',mix-stems[0]-stems[6]);save('estimated_no_kick_clap.wav',mix-est[0]-est[6])
        save('kick_reference.wav',stems[0]);save('kick_estimate.wav',est[0]);save('clap_reference.wav',stems[6]);save('clap_estimate.wav',est[6])
metrics['heldout_mixed_loop_sdr_db_median']=dict(zip(NAMES,np.round(np.median(scores,axis=0),2).tolist()))
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
# write deterministic C++ weights and normalization
def array(name,x):
    x=np.asarray(x);flat=x.ravel()
    return 'inline constexpr float '+name+'['+str(len(flat))+']={\n'+',\n'.join(','.join(format(float(v),'.8g')+('f' if '.' in format(float(v),'.8g') or 'e' in format(float(v),'.8g') else '.0f') for v in flat[i:i+12]) for i in range(0,len(flat),12))+'\n};\n'
with (ROOT/'src'/'OffgridModel.h').open('w') as f:
    f.write('// Procedural OFFGRID original corpus, model v1. No source audio or third-party weights.\n#pragma once\nnamespace groove { namespace offgrid_model {\n')
    f.write('inline constexpr int B=24,C=8,D=72,K=96,J=64,O=200;\n')
    for n,v in zip(['mean','scale','w1','b1','w2','b2','w3','b3'],[mu,sd,*params]):f.write(array(n,v))
    f.write('}}\n')
print(json.dumps(metrics,indent=2),flush=True)
