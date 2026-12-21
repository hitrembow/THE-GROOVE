"""Recombine intact isolated real loops. Source family labels from authorized
folder/session inventory; exact stem sum, weak estimated hit timing is NOT used
for training or reporting onset F1. Only spectral separation is supervised."""
from adaptive0102 import *
def native_pools():
    rows=[];zs={};S=[collections.defaultdict(list) for _ in range(4)];seen=set()
    for r in json.load(open(BASE/'research093/private_split.json')):
        if r['seconds']>=1.2 and not r['pack'].startswith(('808','909')) and r['cat'] in (0,1,2,3,4,5,6,7,15):
            rows.append((r['path'],r['name'],r['split'],2 if r['cat']==15 else group('old'+str(r['cat'])),None))
    for r in json.load(open(BASE/'research094/private_new_split.json')):
        if r['loop'] and r['kind'] in ('hat','shaker'):rows.append((r['path'],r['name'],r['split'],group(r['kind']),None))
    for r in json.load(open(BASE/'research097/private_inventory.json')):
        if r['loop']:
            rows.append((str(BASE/'upload/Percussion Hands Vol.1 (The Groove).zip'),r['name'],0 if r['class'] in ('Conga','Djembe') else 1 if r['class']=='Rebolo' else 3,4,r['bpm']))
    for path,name,s,k,hint in sorted(rows,key=lambda a:-a[2]):
        if path not in zs:zs[path]=zipfile.ZipFile(path)
        x=read(zs[path],name);dur=x.shape[-1]/SR
        sha=hashlib.sha256(np.round(x/max(float(abs(x).max()),1e-8)*32767).astype('<i2').tobytes()).digest()
        if sha in seen:continue
        seen.add(sha)
        fr=re.findall(r'(?<!\d)([6789]\d|1[0-9]\d|200)\s*[-_ ]?bpm',Path(name).stem,re.I)
        bpm=float(hint or (fr[0] if fr else min((b*60/dur for b in (4,8,16,32,64) if 75<b*60/dur<170),key=lambda b:abs(b-126),default=0)))
        bars=round(dur*bpm/240)
        if bpm<=0 or bars<1 or abs(dur*bpm/60-bars*4)>.18:continue
        S[s][k].append((x,bars))
    for z in zs.values():z.close()
    return S
def main():
 P,R=pools();S=native_pools();summary={}
 for s,num,tag in [(0,420,'native_train'),(1,60,'native_cal'),(3,60,'native_test')]:
    rng=np.random.default_rng(102120+s);arr=Arranger(P[s],R[s],102140+s);X=[];Y=[];W=[];waves={};stems={};bpm=[];refs=[];usage=collections.defaultdict(set)
    keys=[k for k in (1,2,3,4) if S[s][k]]
    for i in range(num):
        m,a,r,b=arr.make(i);n=m.shape[-1]
        use=[keys[i%len(keys)]]+list(rng.choice([k for k in keys if k!=keys[i%len(keys)]],int(rng.integers(1,len(keys))),replace=False))
        for k in use:
            gi=int(rng.integers(len(S[s][k])));usage[k].add(gi);w,bars=S[s][k][gi]
            # Duration-normalized native bar; exact linear sum with all
            # channels sharing the same resample ratio. No new audio synthesis.
            j=int(rng.integers(bars));lo=round(j*w.shape[-1]/bars);hi=round((j+1)*w.shape[-1]/bars)
            q=w[:,lo:hi];q=signal.resample(q,n,axis=-1).astype('f4');q/=max(float(np.sqrt(np.mean(q*q))),1e-6);q*=10**rng.uniform(-1.35,-.2)
            a[k]=q
        m=a.sum(0);g=.79/max(float(abs(m).max()),1e-8);a*=g;m=a.sum(0)
        if not np.isfinite(a).all() or abs(m).max()>.791:raise ValueError('bad render')
        xx,yy,ww=mfeatures(m,a,[[] for _ in range(6)],rng,48);X.append(xx);Y.append(yy);W.append(ww)
        if s!=0:waves[str(i)]=m;stems[str(i)]=a[:6];bpm.append(b);refs.append([[] for _ in range(6)])
        if i%100==0:print(tag,i,flush=True)
    np.savez(OUT/f'{tag}_masks.npz',X=np.concatenate(X),Y=np.concatenate(Y),W=np.concatenate(W))
    if s!=0:
      np.savez(OUT/f'{tag}_waves.npz',**waves);np.savez(OUT/f'{tag}_stems.npz',**stems);json.dump({'refs':refs,'bpm':bpm},open(OUT/f'{tag}_truth.json','w'))
    summary[tag]={'mixes':num,'actual_isolated_loop_entries':{NAMES[k]:len(S[s][k]) for k in keys},'used_loops':{NAMES[k]:len(v) for k,v in usage.items()},'mask_windows':num*48,'label_note':'source family from library folder; align by inferred or documented BPM; no manual onset annotations'}
 json.dump(summary,open(OUT/'native_arrangements.json','w'),indent=2);print(summary,flush=True)
if __name__=='__main__':main()
