"""Export quantized numeric parameters only; no recording metadata or audio."""
import sys
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]);out=base/'research0102'
def arr(name,x,typ):
 v=np.asarray(x).reshape(-1);fmt=lambda f: str(int(f)) if typ in ('int8_t','int') else (format(float(f),'.8g')+('f' if '.' in format(float(f),'.8g') or 'e' in format(float(f),'.8g') else '.0f'))
 return 'inline constexpr '+typ+' '+name+'['+str(len(v))+']={\n'+',\n'.join(','.join(fmt(f) for f in v[i:i+24]) for i in range(0,len(v),24))+'\n};\n'
def export(path,ns,model,th):
 m=np.load(model);D,K=m['w1'].shape;J=m['w2'].shape[1];O=m['w3'].shape[1]
 s=f'#pragma once\n#include <cstdint>\nnamespace groove {{namespace {ns} {{\ninline constexpr int D={D},K={K},J={J},O={O};\n'
 for k in ('mean','scale','b1','b2','b3'):s+=arr(k,m[k],'float')
 for k in ('w1','w2','w3'):
  v=m[k];scale=float(abs(v).max())/127;s+=arr(k,np.round(v/scale).astype('i1'),'int8_t')+arr(k+'scale',[scale],'float')
 if th:s+=arr('threshold',m['threshold'],'float')+arr('gap',m['gap'],'int')
 if 'blend' in m:s+=arr('blend',m['blend'],'float')
 path.write_text(s+'}}\n')
export(base/'TheGroove/src/AdaptiveOnset0102.h','adaptive_onset0102',out/'onsets_final.npz',True)
export(base/'TheGroove/src/AdaptiveMask0102.h','adaptive_mask0102',out/'masks_final.npz',False)

if (out/'onsets_relative.npz').exists():export(base/'TheGroove/src/AdaptiveRelative0102.h','adaptive_relative0102',out/'onsets_relative.npz',True)
if (out/'masks_native.npz').exists():export(base/'TheGroove/src/AdaptiveNative0102.h','adaptive_native0102',out/'masks_native.npz',False)
if (out/'onsets_context.npz').exists():export(base/'TheGroove/src/AdaptiveContext0102.h','adaptive_context0102',out/'onsets_context.npz',True)
