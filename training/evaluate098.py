"""Frozen portable C++ test. No test used for threshold/epoch selection."""
import json,sys,struct,subprocess,collections,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from scipy import signal
from handdrum096 import match,stats,SR
def send(p,m,k,o,sr=SR):
    p.stdin.write(struct.pack('<II',m.shape[1],sr));p.stdin.write(np.asarray([m,k,o],dtype='<f4').tobytes());p.stdin.flush()
    b=p.stdout.readline()
    if not b:raise RuntimeError('probe closed unexpectedly')
    return json.loads(b)
def run_group(out,ids,mode):
    arcs=[np.load(out/f'{k}3.npz') for k in ('waves','kick','other')];p=subprocess.Popen([str(out/'kick098_probe')]+(['--gate-only'] if mode=='gate' else []),stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    res={}
    for j in ids:
        a,k,o=(w[str(j)] for w in arcs);r=send(p,a,k,o);res[j]=r
        if mode=='full':print('full case',j,'allow',r['allow'],'base/candidate kick markers',len(r['base']['generic']),len(r['candidate']['generic']),flush=True)
    p.stdin.close();p.wait();assert p.returncode==0
    return res
def batches(out,ids,mode,workers=6):
    res={}
    with ThreadPoolExecutor(max_workers=workers) as e:
        for fut in as_completed([e.submit(run_group,out,ids[j::workers],mode) for j in range(workers)]):
            res.update(fut.result());print(mode,'complete',len(res),'/',len(ids),flush=True)
    return res
def score_gate(g,res):
    result={}
    types=sorted(set(m['kind'] for m in g['meta']))
    for typ in types+['all']:
        ids=[int(j) for j in res if typ=='all' or g['meta'][int(j)]['kind']==typ];tot=np.zeros(3,np.int64);er=[];fp=fn=tp=tn=0
        for j in ids:
            r=res[j];ref=g['truth'][j];pos=bool(ref);allow=bool(r['allow'])
            if pos and allow:tp+=1
            elif pos:fn+=1
            elif allow:fp+=1
            else:tn+=1
            v,ee=match(r['events'] if allow else [],ref);tot+=v;er.extend(ee)
        result[typ]={'cases':len(ids),'tp_loops':tp,'fp_loops':fp,'tn_loops':tn,'fn_loops':fn,'event':stats(tot,er),'loop_sensitivity':tp/max(1,tp+fn),'loop_specificity':tn/max(1,tn+fp)}
    return result
def full_stats(g,res):
    groups=sorted(set(g['meta'][j]['kind'] for j in res));a={}
    for typ in groups+['all']:
        ids=[j for j in res if typ=='all' or g['meta'][j]['kind']==typ];a[typ]={'files':len(ids)}
        for path in ['base','candidate']:
            cases=[res[j][path] for j in ids];neg=[res[j][path] for j in ids if not g['truth'][j]];pos=[res[j][path] for j in ids if g['truth'][j]]
            row={'supported_cases':sum(c['supported'] for c in cases),'neg_files':len(neg),'neg_false_kick_generic_files':sum(bool(c['generic']) for c in neg),'neg_false_kick_generic_events':sum(len(c['generic']) for c in neg),'neg_false_kick_grid_files':sum(bool(c['grid']) for c in neg),'neg_false_kick_grid_events':sum(len(c['grid']) for c in neg),'neg_false_kick_isolated_files':sum(bool(c['isolated']) for c in neg),'neg_false_kick_isolated_events':sum(len(c['isolated']) for c in neg),'neg_any_route_false_files':sum(bool(c['generic'] or c['grid'] or c['isolated']) for c in neg),'neg_precision_null':sum(c['max_remove']==0 for c in neg),'neg_deep_null':sum(c['max_deep']==0 for c in neg),'neg_precision_unprotected_null':sum(c['max_unprotected']==0 for c in neg),'neg_deep_unprotected_null':sum(c['max_deep_unprotected']==0 for c in neg),'neg_max_remove_error':max((c['max_remove'] for c in neg),default=0),'neg_max_deep_error':max((c['max_deep'] for c in neg),default=0),'neg_stereo_corr_delta_max':max((c['stereo_delta'] for c in neg),default=0),'pos_files':len(pos),'pos_kick_stem_supported':sum(c['supported'] for c in pos),'pos_median_removal_snr_db':float(np.median([c['removal_snr'] for c in pos])) if pos else None,'pos_median_solo_snr_db':float(np.median([c['solo_snr'] for c in pos])) if pos else None,'bypass_null':sum(c['bypass']==0 for c in cases),'finite_length':sum(c['finite'] for c in cases)}
            for lane in ['generic','grid','isolated']:
                total=np.zeros(3,np.int64);err=[]
                for j in ids:
                    v,e=match(res[j][path][lane],g['truth'][j]);total+=v;err.extend(e)
                row[lane+'_event']=stats(total,err)
            a[typ][path]=row
        a[typ]['other_stems_and_markers_exact_same']=sum(res[j]['base']['other_hash']==res[j]['candidate']['other_hash'] for j in ids)
    return a
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=base/'research098';g=json.load(open(out/'truth3.json'))
    ids=list(range(len(g['truth'])))
    gate=batches(out,ids,'gate');gstat=score_gate(g,gate);json.dump(gate,open(out/'gate_raw.json','w'));json.dump(gstat,open(out/'gate_metrics.json','w'),indent=2);print('GATE',json.dumps(gstat),flush=True)
    # ALL clean independent top loops and all augmented low tom/conga
    # negatives; deterministic evenly spaced 12 per positive kind (24).
    fullids=[]
    for typ in sorted(set(m['kind'] for m in g['meta'])):
        ix=[i for i,m in enumerate(g['meta']) if m['kind']==typ]
        if g['truth'][ix[0]]:ix=[ix[j] for j in np.linspace(0,len(ix)-1,12,dtype=int)]
        fullids+=ix
    full=batches(out,sorted(fullids),'full',6);fstat=full_stats(g,full);json.dump(full,open(out/'full_raw.json','w'));json.dump(fstat,open(out/'full_metrics.json','w'),indent=2);print('FULL',json.dumps(fstat),flush=True)
    # Same six cases at 44.1/48/96, preservation of gate outcome.
    rates={};data=np.load(out/'waves3.npz');kick=np.load(out/'kick3.npz');other=np.load(out/'other3.npz')
    ix=[i for i,m in enumerate(g['meta']) if m['kind']=='real_top_no_kick'][:3]+[i for i,m in enumerate(g['meta']) if m['kind']=='full_drums_regular'][:3]
    for sr in [44100,48000,96000]:
        p=subprocess.Popen([str(out/'kick098_probe'),'--gate-only'],stdin=subprocess.PIPE,stdout=subprocess.PIPE);res=[]
        for i in ix:
            wavs=[z[str(i)] for z in [data,kick,other]]
            if sr!=SR:wavs=[signal.resample_poly(w,sr//np.gcd(sr,SR),SR//np.gcd(sr,SR),axis=-1).astype('f4') for w in wavs]
            res.append(send(p,*wavs,sr=sr)['allow'])
        p.stdin.close();p.wait();rates[str(sr)]=res
    json.dump(rates,open(out/'sample_rate_metrics.json','w'),indent=2)
