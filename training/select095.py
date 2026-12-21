"""Choose representation using validation only, before reading any test metrics."""
import sys,json,shutil
from pathlib import Path
out=Path(sys.argv[1])
a=json.load(open(out/'selection.json'));b=json.load(open(out/'selection_raw.json'))
# Both candidates used exactly the same validation weights and calibration protocol.
use_raw=b['validation_score']>a['validation_score']
chosen=b if use_raw else a
selection={'embedding':a,'embedding_plus_raw':b,'selected_representation':'embedding_plus_raw' if use_raw else 'embedding','validation_score':chosen['validation_score'],'thresholds':chosen['thresholds'],'test_used_for_selection':False}
if use_raw:
    shutil.copyfile(out/'model.npz',out/'model_embedding.npz');shutil.copyfile(out/'model_raw.npz',out/'model.npz')
    for key in ('newtest','original','oldtest','094test'):
        shutil.copyfile(out/f'{key}_python_raw.npy',out/f'{key}_python.npy')
json.dump(selection,open(out/'selection.json','w'),indent=2);print(json.dumps(selection),flush=True)
