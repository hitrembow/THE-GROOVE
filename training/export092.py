"""Export numeric parameters only, with int8 quantization and calibrated blend.
Use compiled probe outputs to verify inference against held-out real waveforms.
"""
import sys,json,base64,os
from pathlib import Path
import numpy as np
out=Path(sys.argv[1]);src=Path(sys.argv[2]);m=json.load(open(out/'ensemble.json'))
# Base and masked-label specialist. The texture and continuous-window
# experiments are not included: they didn't convincingly generalize.
text=''
def arr(n,a):return 'inline constexpr float '+n+'[]={'+','.join(f'{v:.8e}f' for v in np.asarray(a).ravel())+'};\n'
for alias,name in [('general','model'),('specialist','specialist')]:
 f=np.load(out/(name+'.npz'));text+='namespace '+alias+' {\n';text+=f'inline constexpr int D={f["w1"].shape[0]},K={f["w1"].shape[1]},J={f["w2"].shape[1]},O={f["w3"].shape[1]};\n'
 for k in ['mean','scale','b1','b2','b3']:text+=arr(k,f[k])
 for i in [1,2,3]:
  a=f['w'+str(i)];scale=max(np.max(abs(a))/127,1e-8);q=np.clip(np.round(a/scale),-127,127).astype(np.int8);encoded=base64.b64encode(q.tobytes()).decode();text+=f'inline constexpr float s{i}={scale:.10e}f;\ninline const auto w{i}=decode(\n'+''.join('"'+encoded[j:j+1000]+'"\n' for j in range(0,len(encoded),1000))+f', {q.size});\n'
 text+='}\n'
w=np.array(m['weights']);t=np.array(m['threshold']);text+=arr('legacyWeight',w[:,0])+arr('generalWeight',w[:,1])+arr('specialistWeight',w[:,2])+arr('logitThreshold',np.log(t/(1-t)))
# Each chunk can be uploaded independently to a private GitHub tree.
chunks=[];current=''
for line in text.splitlines(True):
 if len(current)+len(line)>60000 and current:chunks.append(current);current=''
 current+=line
if current:chunks.append(current)
for i,c in enumerate(chunks):(src/f'Recognition092_{i:02}.inc').write_text(c)
header='''#pragma once
#include <vector>
#include <cstdint>
#include <string_view>
namespace groove { namespace recognition092 {
inline std::vector<int8_t> decode(std::string_view input,size_t expected){
    std::vector<int8_t> result;result.reserve(expected);unsigned val=0;int bits=-8;
    for(unsigned char c:input){int n=c>='A'&&c<='Z'?c-'A':c>='a'&&c<='z'?c-'a'+26:c>='0'&&c<='9'?c-'0'+52:c=='+'?62:c=='/'?63:-1;
        if(n<0)break;val=(val<<6)|unsigned(n);bits+=6;if(bits>=0){result.push_back(static_cast<int8_t>((val>>bits)&255u));bits-=8;}
    }if(result.size()!=expected)result.assign(expected,0);return result;
}
'''+''.join(f'#include "Recognition092_{i:02}.inc"\n' for i in range(len(chunks)))+'}}\n'
(src/'Recognition092.h').write_text(header); print('chunks',len(chunks),'size',len(text))
