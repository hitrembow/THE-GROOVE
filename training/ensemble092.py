import sys
from pathlib import Path
ROOT=Path(sys.argv[1])
import numpy as np,json
from sklearn.metrics import precision_recall_fscore_support
root=str(ROOT)+'/'; feat=np.load(root+'features.npz');a=np.load(root+'model.npz');b=np.load(root+'specialist.npz');y=feat['VY'];ty=feat['TY'];base=np.load(root+'val_baseline.npy');tb=np.load(root+'test_baseline.npy')
Pv=np.stack([base,a['val_probs'],b['val_probs'][:,:15]]);Pt=np.stack([tb,a['test_probs'],b['test_probs'][:,:15]])
weights=[];threshold=[];pred=np.zeros_like(y);res=np.zeros_like(ty);opts=[]
def fs(y,p):
 return 2*np.sum(y*p)/(np.sum(y)+np.sum(p)+1e-10)
for k in range(15):
 if k>=12:ww=[1,0,0];th=.5
 else:
  candidates=[]
  for i in range(5):
   for j in range(5-i):
    w=np.array([i,j,4-i-j])/4;s=(Pv[:,:,k]*w[:,None]).sum(0)
    rr=max((fs(y[:,k],s>=t),t) for t in np.arange(.15,.86,.025))
    # penalize introducing extra network if difference negligible.
    candidates.append((rr[0]-.0015*sum(w>0),rr[0],w.tolist(),rr[1]))
  _,score,ww,th=max(candidates,key=lambda x:x[0]);opts.append(score)
 weights.append(ww);threshold.append(th);pred[:,k]=(Pv[:,:,k]*np.array(ww)[:,None]).sum(0)>=th;res[:,k]=(Pt[:,:,k]*np.array(ww)[:,None]).sum(0)>=th
 print(k,ww,round(th,3),'val',round(fs(y[:,k],pred[:,k]),3),'test',round(fs(ty[:,k],res[:,k]),3))
def met(y,p):
 a,b,c,d=precision_recall_fscore_support(y,p>=.5,average=None,zero_division=0);return {'f1':c.tolist(),'precision':a.tolist(),'recall':b.tolist(),'support':d.tolist(),'macro_f1':float(np.mean(c[:12]))}
metrics={'baseline':{'val':met(y,base),'test':met(ty,tb)},'ensemble':{'val':met(y,pred),'test':met(ty,res),'test_single':met(ty[feat['TM']==0],res[feat['TM']==0]),'test_mixed':met(ty[feat['TM']==1],res[feat['TM']==1])},'weights':weights,'threshold':threshold}
json.dump(metrics,open(root+'ensemble.json','w'),indent=2)
print('macro',metrics['baseline']['test']['macro_f1'],metrics['ensemble']['test']['macro_f1'])
