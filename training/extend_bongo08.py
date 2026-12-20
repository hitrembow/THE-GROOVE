"""Preserve first cross-library transfer benchmark, then split the second real
bongo bank by pattern code across all BPMs, not by random event. Shared bank
means this second benchmark is within-library, not independent collection."""
from pathlib import Path
import numpy as np,json,re,collections,shutil
from prepare_real08 import OUT
for f in ['audit_metrics.json','recognition_metrics.json','mask_metrics.json','index.npz']:
 src=OUT/f
 if src.exists():shutil.copy2(src,OUT/('independent_'+f))
b=np.load(OUT/'index.npz');files=b['files'];groups=b['groups'];names=b['names'];s=b['splits'].copy()
ids=np.flatnonzero(groups=='bongos_bpm_collection')
pat={}
for fid in ids:
 m=re.search(r'\b(t?\d+)\.wav$',names[fid].lower())
 key=m.group(1) if m else names[fid].lower()
 pat.setdefault(key,[]).append(fid)
rng=np.random.default_rng(10893);keys=rng.permutation(sorted(pat))
for i,k in enumerate(keys):
 sp=2 if i<max(1,round(.23*len(keys))) else 1 if i<max(2,round(.40*len(keys))) else 0
 s[np.isin(files,pat[k])]=sp
np.savez(OUT/'index.npz',labels=b['labels'],files=files,splits=s,names=names,groups=groups)
audit=json.loads((OUT/'audit_metrics.json').read_text());lab=b['labels']
fileclasses=np.array([lab[np.flatnonzero(files==i)[0]] for i in range(len(names))]);fs=np.array([s[np.flatnonzero(files==i)[0]] for i in range(len(names))])
audit['source_files_by_class_split']=np.stack([np.bincount(fileclasses[fs==k],minlength=15) for k in range(3)]).tolist()
audit['notes']+=' Second pass includes additional Bongo collection, reserving whole filename pattern codes across BPMs. Test shares that collection; earlier fully heldout-bank result is kept separately.'
audit['bongo_second_collection_pattern_groups']=len(keys)
(OUT/'audit_metrics.json').write_text(json.dumps(audit,indent=2))
f=json.loads((OUT/'files.json').read_text())
for i,row in enumerate(f):row['split']=['train','validation','test'][fs[i]]
(OUT/'files.json').write_text(json.dumps(f,indent=2))
print('New split counts',audit['source_files_by_class_split'],'pattern groups',len(keys),'file split counts',np.bincount(fs),flush=True)
