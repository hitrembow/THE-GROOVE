"""Exploratory fusion after first diagnostic, calibrated only on val/cal.
No test-set predictions used to choose blend or threshold. Diagnostic results
are repeated, not new blind results. The production recognizer remains unchanged.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from recognition093 import C,NAMES,metrics
from recognition094 import get_encoder,embed,load_np
base=Path(sys.argv[1]).resolve();out=base/'research095';prev=base/'research094';hist=base/'research093'
K=[6,7,10,16];m=np.load(out/'model.npz');p=np.load(prev/'transfer_model.npz');t4=p['threshold'];t5=m['threshold']
enc=[get_encoder(base/'TheGroove/src',k) for k in ('general','specialist')]
def predict(ds):
    emb=embed(ds['X'],enc)
    x4=np.clip((emb-p['mean'])/p['scale'],-20,20);prob4=expit(x4@p['w']+p['b'])
    x=np.concatenate([emb,ds['X']],1) if len(m['mean'])>413 else emb
    x=np.clip((x-m['mean'])/m['scale'],-20,20)
    if int(m['mode']):q=expit(np.maximum(0,np.maximum(0,x@m['w1']+m['b1'])@m['w2']+m['b2'])@m['w3']+m['b3'])
    else:q=expit(x@m['w1']+m['b1'])
    return prob4,q
def margin(p,t):return logit(np.clip(p,1e-6,1-1e-6))-logit(t)
datasets=[]
for s in (1,2):
    for domain,loc in [('historic',hist),('094',prev),('new_mixed',out)]:
        ds=load_np(loc/f'data{s}.npz');a,b=predict(ds);datasets.append((domain,s,ds,margin(a[:,K],t4[K]),margin(b,t5)))
    ds=load_np(out/f'original{s}.npz');a,b=predict(ds);datasets.append(('new_original',s,ds,margin(a[:,K],t4[K]),margin(b,t5)))
def calc(k,i,alpha,bias):
    vals={}
    for domain,s,d,a,b in datasets:
        ok=d['M'][:,k]>0;Y=d['Y'][ok,k];z=((1-alpha)*a[:,i]+alpha*b[:,i]+bias)[ok]>=0
        if Y.sum()<8:continue
        f=float(2*np.sum(Y*z)/max(1,Y.sum()+z.sum()));vals[(domain,s)]=f
    return vals
alpha=[];bias=[];info={}
for i,k in enumerate(K):
    basevals=calc(k,i,0,0);newvals=calc(k,i,1,0);candidates=[]
    for a in np.arange(0,1.001,.05):
        for b in np.arange(-1.5,1.501,.15):
            values=calc(k,i,a,b)
            oldkeys=[key for key in values if key[0] in ('historic','094')]
            newkeys=[key for key in values if key[0].startswith('new')]
            # Hold historic classifier performance approximately constant on
            # every validation/calibration split with enough positive labels.
            if oldkeys and (np.mean([values[x]-basevals[x] for x in oldkeys])<-.015 or min(values[x]-basevals[x] for x in oldkeys)<-.04):continue
            if newkeys and np.mean([values[x]-basevals[x] for x in newkeys])<.015:continue
            score=.6*np.mean([values[x] for x in newkeys])+.4*np.mean([values[x] for x in oldkeys] or [values[x] for x in newkeys])
            candidates.append((score,-abs(b),a,b,values))
    if candidates:_,_,a,b,values=max(candidates,key=lambda x:x[:4])
    else:a=b=0.;values=basevals
    alpha.append(float(a));bias.append(float(b));info[NAMES[k]]={'alpha':float(a),'bias':float(b),'base':{str(k):v for k,v in basevals.items()},'specialist':{str(k):v for k,v in newvals.items()},'guard':{str(k):v for k,v in values.items()}}
np.savez(out/'guard.npz',alpha=alpha,bias=bias,active=K)
# Evaluate repeated diagnostics using compiled probability arrays.
outcomes={}
for key,dsfile,p4file in [('newtest',out/'data3.npz',out/'newtest_094.npy'),('original',out/'original3.npz',out/'original_094.npy'),('oldtest',hist/'data3.npz',prev/'oldtest_094.npy'),('094test',prev/'data3.npz',prev/'newtest_094.npy')]:
    D=np.load(dsfile);a=np.load(p4file);b=np.load(out/f'{key}_095.npy');A=margin(a[:,K],t4[K]);B=margin(b[:,K],t5)
    prob=a.copy();prob[:,K]=expit((1-np.array(alpha))*A+np.array(alpha)*B+np.array(bias));t=t4.copy();t[K]=.5
    outcomes[key]=metrics(D['Y'],prob,D['M'],t,[k for k in K if (D['Y'][:,k]*D['M'][:,k]).sum()>=3])
json.dump({'fit_only_val_cal':True,'diagnostics_repeated_after_first_evaluation':True,'selection':info,'repeated_diagnostics':outcomes},open(out/'guard_metrics.json','w'),indent=2)
print(json.dumps({k:{'alpha':a,'bias':b} for k,a,b in zip([NAMES[i] for i in K],alpha,bias)},indent=2))
for k,v in outcomes.items():print(k,{k:round(v['f1']*100,1) for k,v in v['classes'].items()})
