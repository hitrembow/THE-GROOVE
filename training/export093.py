"""Export research-only numeric model weights; do not activate in default plugin."""
import numpy as np,sys,json,base64
from pathlib import Path
out=Path(sys.argv[1]);src=Path(sys.argv[2])
def arr(n,a):return 'inline constexpr float '+n+'[]={'+','.join(f'{v:.8e}f' for v in np.asarray(a).ravel())+'};\n'
def qarr(n,a):
 a=np.asarray(a);s=max(float(np.max(abs(a)))/127,1e-8);q=np.clip(np.round(a/s),-127,127).astype(np.int8)
 e=base64.b64encode(q.tobytes()).decode()
 return f'inline constexpr float scale_{n}={s:.10e}f;\ninline const auto {n}=recognition092::decode(\n'+''.join('"'+e[j:j+1000]+'"\n' for j in range(0,len(e),1000))+f', {q.size});\n'
m=np.load(out/'model.npz');t=np.load(out/'transfer_model.npz')
text='namespace learned {\n'+''.join(arr(k,m[k]) for k in ('mean','scale','b1','b2','b3','threshold'))+''.join(qarr(k,m[k]) for k in ('w1','w2','w3'))+'}\n'
text+='namespace transfer {\n'+''.join(arr(k,t[k]) for k in ('mean','scale','b','threshold'))+qarr('w',t['w'])+'}\n'
chunks=[];current=''
for line in text.splitlines(True):
 if len(current)+len(line)>58000 and current:chunks.append(current);current=''
 current+=line
if current:chunks.append(current)
for i,c in enumerate(chunks):(src/f'Recognition093_{i:02}.inc').write_text(c)
(src/'Recognition093.h').write_text('#pragma once\n#include "Recognition092.h"\nnamespace groove { namespace recognition093 {\n'+''.join(f'#include "Recognition093_{i:02}.inc"\n' for i in range(len(chunks)))+'}}\n')
print('Exported experimental numeric models',len(chunks),'chunks',len(text),'bytes')
