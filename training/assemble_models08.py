"""Install numerical weights as small include fragments. No input audio."""
from pathlib import Path
from prepare_real08 import ROOT,OUT
base=(OUT/'drum_base.h').read_text();spec=(OUT/'drum_specialist.h').read_text()
i=base.index('namespace subtype');j=spec.index('namespace family');k=spec.index('namespace subtype')
drum=base[:i]+spec[j:k].replace('namespace family','namespace kick_specialist',1)+spec[k:]
def split(name,content):
 src=ROOT/'src';parts=[];part=''
 for ln in content.splitlines(keepends=True):
  if len(part)+len(ln)>195000:
   parts.append(part);part=''
  part+=ln
 if part:parts.append(part)
 for i,p in enumerate(parts):
  (src/f'{name}_{i:02}.inc').write_text(p)
 (src/(name+'.h')).write_text('#pragma once\n'+''.join(f'#include "{name}_{i:02}.inc"\n' for i in range(len(parts))))
 # Includes are textually identical to the validated source.
 assert ''.join((src/f'{name}_{i:02}.inc').read_text() for i in range(len(parts)))==content
 for old in src.glob(f'{name}_*.inc'):
  if int(old.stem.rsplit('_',1)[-1])>=len(parts):old.unlink()
 print(name,len(parts),'fragments',len(content),'bytes')
split('RealDrum08',drum);split('RealMask08',(OUT/'mask64.h').read_text())
