"""Actual heldout WAV mixtures, grouped DSP invariants and descriptive SNR.
This does not train a separator. Compare exactly the same masks before/after
family grouping. No generated percussion, no audio exported."""
import sys,json,struct,subprocess
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]);out=base/'research097';prev=base/'research095'
ds=np.load(prev/'original3.npz');W=np.load(prev/'original_waves3.npy',mmap_mode='r')
hand=np.flatnonzero(ds['Y'][:,16]>0);other=np.flatnonzero((ds['Y'][:,16]==0)&(ds['M'][:,16]>0))
rng=np.random.default_rng(9681);p=subprocess.Popen([str(out/'group097_probe')],stdin=subprocess.PIPE,stdout=subprocess.PIPE);R=[]
for i in range(16):
    n=30870;h=np.zeros((2,n),np.float32);o=h.copy()
    for pool,dst,st,db in [(hand,h,2205,0),(hand,h,11025,-8),(other,o,2205,-3),(other,o,17640,-4)]:
        w=W[int(rng.choice(pool))];q=min(w.shape[1],n-st);dst[:,st:st+q]+=w[:,:q]*10**(db/20)
    a=h+o;peak=max(abs(a).max(),1e-8);a/=peak;h/=peak;o/=peak
    p.stdin.write(struct.pack('<I',n));p.stdin.write(np.ascontiguousarray(np.stack([a,h,o]),dtype='<f4').tobytes());p.stdin.flush();b=p.stdout.read(15*4)
    if len(b)!=15*4:raise RuntimeError('group probe closed')
    R.append(np.frombuffer(b,dtype='<f4').copy());print('group test',i+1,flush=True)
p.stdin.close();p.wait();r=np.stack(R);ok=r[:,0]>0;mov=r[:,9]>0
outcomes={'mixtures':len(r),'family_supported':int(ok.sum()),'other_stems_and_markers_unchanged':int(r[:,1].sum()),'bypass_max_abs_error':float(r[:,2].max()),'solo_max_abs_change_from_grouping':float(r[:,3].max()),'stereo_correlation_max_change':float(r[:,4].max()),'removal_complement_max_error':float(r[:,5].max()),'median_extraction_snr_db_old':float(np.median(r[ok,6])) if ok.any() else None,'median_extraction_snr_db_grouped':float(np.median(r[ok,7])) if ok.any() else None,'median_remaining_other_snr_db':float(np.median(r[ok,8])) if ok.any() else None,'manual_move_successes':int(mov.sum()),'other_marker_positions_unchanged_when_moved':int(r[mov,10].sum()),'moved_audio_finite_and_length_preserved':int(r[mov,11].sum()),'family_pattern_transfer_nonempty':int((r[:,12]>0).sum()),'separate_hit_counts_total':int(r[:,13].sum()),'grouped_hit_counts_total':int(r[:,14].sum()),'notes':'Sixteen placed mixtures of authentic heldout one-shot excerpts; baseline mask support required. SNR against exact input components not perceptual quality. Stereo/group comparisons at bypass, not proof of phase-free time editing.'}
json.dump(outcomes,open(out/'group_metrics.json','w'),indent=2);print(outcomes)
