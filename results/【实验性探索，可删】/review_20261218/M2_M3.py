from pathlib import Path
from collections import defaultdict
import hashlib,csv,numpy as np
D=Path(__file__).resolve().parent
P=D.parent.parent/'appendix'
M=P/'sdxl_M0-M4_20261218'
R=M/'runs'
E=P/'unseen_generator_test_features_20261218'
B=P/'cross_domain_v2_20261217/replay'
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
old=set((M/'old_hashes.txt').read_text().split())
extra=rows(E/'test_index.csv')
keep=np.array([r['sha256'] not in old for r in extra])
src=np.array([r['source'] for r in rows(B/'indices/test.csv')]+[r['source'] for r,k in zip(extra,keep) if k])
assert len(src)==8459
real=['imdb','ffhq','celeba']
fake=['palette','stylegan3','flux1_dev','flux1_pro','sd15','stargan','vqgan','sdxl']
idx={k:src==k for k in real+fake}
g=defaultdict(list)
for seed in range(3):
 def load(n):
  a=np.load(R/f'M{n}_{seed}.npz')
  v=a['val'][2];t=a['test'][2];c=a['cut'][2]
  # 0 at validation median and 1 at original cutoff
  m=np.median(v)
  return (v-m)/(c-m),(t-m)/(c-m)
 a,b=load(2);c,d=load(3)
 methods={'M2':(a,b),'M3':(c,d),'OR':(np.maximum(a,c),np.maximum(b,d))}
 for scale in [.75,.85,.95,1.05,1.15,1.25]:methods[f'max{scale}']=(np.maximum(a,scale*c),np.maximum(b,scale*d))
 for w in [.25,.5,.75]:methods[f'w{w}']=(a*w+c*(1-w),b*w+d*(1-w))
 for name,(v,t) in methods.items():
  for i,view in enumerate('OU'):
   x=t[i]
   def record(tag,thr):
    rates=np.array([(x[idx[k]]>=thr).mean()*100 for k in real+fake])
    g[view,name,tag].append(np.r_[rates,rates[3:7].mean(),rates[3:7].min(),rates[3:].min()])
   record('fixed',1.)
   record('val1',np.nextafter(np.sort(v,axis=1)[:,-11].max(),np.inf))
   for q in [1,5,10,20,30,50]:
    cut=max(np.sort(x[idx[k]])[-1-int(idx[k].sum()*q/100)] for k in real)
    record(f'diag{q}',np.nextafter(cut,np.inf))
   for q in [80,90,95]:
    cut=min(np.sort(x[idx[k]])[idx[k].sum()-int(np.ceil(q*idx[k].sum()/100))] for k in fake)
    record(f'recall{q}',cut)
with (D/'M2_M3.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['view','method','threshold']+real+fake+['macro4','min4','min8'])
 for k,z in g.items():
  v=np.mean(z,0);w.writerow([*k,*v.round(4)])
  if (k[0]=='O' and k[2] in ['val1','diag10','recall90']) or k[1]=='OR' and k[2] in ['fixed','diag5','diag20','diag30','recall80','recall95','val1','recall90']:
   print(*k,' '.join(str(q) for q in v.round(1)))

