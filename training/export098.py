"""Portable int8 neural weights, no WAVs or per-recording features."""
from pathlib import Path
import numpy as np,sys,base64
m=np.load(Path(sys.argv[1])/'model_final.npz');src=Path(sys.argv[2])
def arr(n,a):return 'inline constexpr float '+n+'[]={'+','.join(f'{v:.8e}f' for v in np.asarray(a).ravel())+'};\n'
def weights(i,a):
    scale=max(float(np.max(abs(a)))/127,1e-10);q=np.clip(np.round(a/scale),-127,127).astype(np.int8);e=base64.b64encode(q.tobytes()).decode()
    return f'inline constexpr float s{i}={scale:.10e}f;\ninline const auto w{i}=recognition092::decode(\n'+''.join('"'+e[j:j+1000]+'"\n' for j in range(0,len(e),1000))+f', {q.size});\n'
s='#pragma once\n#include "Recognition092.h"\nnamespace groove { namespace kick098 {\n'+f'inline constexpr int D={m["w1"].shape[0]},H={m["w1"].shape[1]},J={m["w2"].shape[1]},gap={int(m["gap"])};\ninline constexpr float threshold={float(m["threshold"]):.9f}f,strong={float(m["strong"]):.9f}f;\n'
s+=arr('mean',m['mean'])+arr('scale',m['scale'])
for i in range(1,4):s+=arr('b'+str(i),m['b'+str(i)])+weights(i,m['w'+str(i)])
(src/'Kick098.h').write_text(s+'}}\n');print('export bytes',len(s))
