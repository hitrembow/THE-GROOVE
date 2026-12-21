"""Export only numeric parameters, with per-tensor int8 quantization."""
import sys
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]);m=np.load(base/'research099/model.npz')
def arr(name,x,typ):
 v=np.asarray(x).reshape(-1);fmt=lambda f: str(int(f)) if typ=='int8_t' else (format(float(f),'.8g')+('f' if '.' in format(float(f),'.8g') or 'e' in format(float(f),'.8g') else '.0f'))
 return 'inline constexpr '+typ+' '+name+'['+str(len(v))+']={\n'+',\n'.join(','.join(fmt(f) for f in v[i:i+24]) for i in range(0,len(v),24))+'\n};\n'
s='#pragma once\n#include <cstdint>\nnamespace groove {namespace family099 {\ninline constexpr int D=325,K=112,J=80,C=7,B=64,O=448;\n'
for k in ('mean','scale','b1','b2','b3'):s+=arr(k,m[k],'float')
for k in ('w1','w2','w3'):
 v=m[k];scale=float(abs(v).max())/127;s+=arr(k,np.round(v/scale).astype('i1'),'int8_t')+arr(k+'scale',[scale],'float')
(base/'TheGroove/src/Family099.h').write_text(s+'}}\n')
