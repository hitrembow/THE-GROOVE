"""Common-window mask benchmark, held-out historical source groups.
Do not interpret the mask scores as per-event classification accuracy."""
import sys,json,re
from pathlib import Path
import numpy as np
from family099 import NAMES
base=Path(sys.argv[1]);out=base/'research099'
text=''.join(p.read_text() for p in sorted((base/'TheGroove/src').glob('RealMask08_*.inc')))
def old(k,shape):
 a=re.search(r'float '+k+r'\[\d+\]=\{(.*?)\};',text,re.S).group(1).replace('f','')
 return np.fromstring(a,sep=',',dtype='f4').reshape(shape)
pold={k:old(k,shape) for k,shape in [('mean',(325,)),('scale',(325,)),('w1',(325,128)),('b1',(128,)),('w2',(128,96)),('b2',(96,)),('w3',(96,960)),('b3',(960,))]}
pn=dict(np.load(out/'model.npz'))
def run(p,x,c):
 h=np.maximum((x-p['mean'])/p['scale']@p['w1']+p['b1'],0);z=np.maximum(h@p['w2']+p['b2'],0);v=(z@p['w3']+p['b3']).reshape(-1,64,c);v-=v.max(-1,keepdims=True);q=np.exp(v);return q/q.sum(-1,keepdims=True)
te=np.load(out/'data3.npz');x=te['X'];y=te['Y'];sw=te['W'];part=te['partial']
result={}
for label,p,c in [('legacy',pold,15),('candidate',pn,7)]:
 e=[];den=[];loss=[];neg=[];pos=[]
 for i in range(0,len(x),256):
  sl=slice(i,i+256);a=y[sl];w=sw[sl];pt=part[sl];q=run(p,x[sl],c)
  if c==15:q=np.stack([q[:,:,9],q[:,:,:3].sum(-1),q[:,:,3],q[:,:,4:6].sum(-1),q[:,:,6:8].sum(-1),q[:,:,10],q[:,:,[8,11,12,13,14]].sum(-1)],-1)
  m=~pt;e.append((np.abs(q[m]-a[m])*w[m,:,None]).sum((0,1)));den.append((a[m]*w[m,:,None]).sum((0,1)))
  ce=-(a*np.log(q+1e-8)).sum(-1);ce[pt]=-(a[pt,:,0]*np.log(q[pt,:,0]+1e-8)+(1-a[pt,:,0])*np.log(1-q[pt,:,0]+1e-8));loss.extend((ce*w).sum(-1))
  mass=(q[:,:,0]*w).sum(-1);targ=(a[:,:,0]*w).sum(-1);neg.extend(mass[pt&(targ<1e-8)]);pos.extend(mass[pt&(targ>.25)])
 d=np.sum(den,0);er=np.sum(e,0)
 result[label]={'cross_entropy':float(np.mean(loss)),'abs_mask_error':{k:float(er[j]/d[j]) if d[j]>1e-6 else None for j,k in enumerate(NAMES)},'kick_mass_on_negative_top_mean':float(np.mean(neg)),'kick_mass_on_positive_top_mean':float(np.mean(pos))}
json.dump(result,open(out/'comparison.json','w'),indent=2);print(json.dumps(result,indent=2))
