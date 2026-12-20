import json,subprocess,sys
import numpy as np
from prepare_real08 import OUT,NAMES
b=np.load(OUT/'index.npz');w=np.load(OUT/'waves.npy',mmap_mode='r')
ids=np.flatnonzero(b['splits']==2);y=b['labels'][ids];x=np.ascontiguousarray(w[ids,:11907])
p=np.frombuffer(subprocess.check_output([sys.argv[1]],input=x.tobytes()),np.float32).reshape(len(x),15)
truth=np.maximum(0,y-2);pred=p[:,2:].argmax(1);names=['Hat']+NAMES[3:]
d={'events':len(ids),'top1_family':float(np.mean(pred==truth)),'by_family':{c:{'support':int((truth==k).sum()),'recall':float(np.mean(pred[truth==k]==k)) if any(truth==k) else None,'precision':float(np.mean(truth[pred==k]==k)) if any(pred==k) else None} for k,c in enumerate(names)}}
for c in [0,1]:
 # Deployed conditional head incl acoustic guard; generic hat is an abstention.
 q=np.flatnonzero(y==c);pp=p[q]
 exact=(pp[:,c]>.62)&(pp[:,c]>.80*pp[:,2])&(pred[q]==0)
 d[NAMES[c]+'_exact_subtype']={'support':len(q),'recall':float(np.mean(exact))}
(OUT/'native_event_metrics.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
