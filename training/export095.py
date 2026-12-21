"""Numerical weights only; serialize the research head, never its training audio."""
import sys,base64,numpy as np
from pathlib import Path
out=Path(sys.argv[1]);src=Path(sys.argv[2]);m=np.load(out/'model.npz')
def arr(n,a):return 'inline constexpr float '+n+'[]={'+','.join(f'{v:.8e}f' for v in np.asarray(a).ravel())+'};\n'
def weights(n,a):
    scale=max(float(np.max(abs(a)))/127,1e-8);q=np.clip(np.round(a/scale),-127,127).astype(np.int8);e=base64.b64encode(q.tobytes()).decode()
    return f'inline constexpr float s{n}={scale:.10e}f;\ninline const auto w{n}=recognition092::decode(\n'+''.join('"'+e[j:j+1000]+'"\n' for j in range(0,len(e),1000))+f', {q.size});\n'
mode=int(m['mode'])
s='#pragma once\n#include "Recognition092.h"\nnamespace groove { namespace recognition095 {\n'+f'inline constexpr bool nonlinear={str(bool(mode)).lower()};\n'
s+= ''.join(arr(k,m[k]) for k in ('mean','scale','threshold'))
s+='inline constexpr int active[]={6,7,10,16};\n'
if mode:
    s+=f'inline constexpr int D={m["w1"].shape[0]},H={m["w1"].shape[1]},J={m["w2"].shape[1]},O=4;\n'
    for i in range(1,4):s+=arr('b'+str(i),m['b'+str(i)])+weights(i,m['w'+str(i)])
else:
    s+=f'inline constexpr int D={m["w1"].shape[0]},H=1,J=1,O=4;\n'
    s+=arr('b1',m['b1'])+weights(1,m['w1'])
    s+='inline constexpr float b2[]={0},b3[]={0},s2=0,s3=0;\ninline const std::vector<int8_t> w2,w3;\n'
s+='}}\n'
(src/'Recognition095.h').write_text(s);print('export bytes',len(s))
