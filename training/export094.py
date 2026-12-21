"""Export only numeric 0.9.4 experimental adapter, preserving 0.9.3/0.9.2."""
import sys,base64,numpy as np
from pathlib import Path
out=Path(sys.argv[1]);src=Path(sys.argv[2]);t=np.load(out/'transfer_model.npz')
def arr(n,a):return 'inline constexpr float '+n+'[]={'+','.join(f'{v:.8e}f' for v in np.asarray(a).ravel())+'};\n'
a=t['w'];s=max(float(np.max(abs(a)))/127,1e-8);q=np.clip(np.round(a/s),-127,127).astype(np.int8)
e=base64.b64encode(q.tobytes()).decode()
text='#pragma once\n#include "Recognition092.h"\nnamespace groove { namespace recognition094 {\n'+''.join(arr(k,t[k]) for k in ('mean','scale','b','threshold'))+f'inline constexpr float scale_w={s:.10e}f;\ninline const auto w=recognition092::decode(\n'+''.join('"'+e[j:j+1000]+'"\n' for j in range(0,len(e),1000))+f', {q.size});\n'+'}}\n'
(src/'Recognition094.h').write_text(text)
print('Numeric adapter exported',len(text),'bytes')
