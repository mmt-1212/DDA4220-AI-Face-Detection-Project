import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np,torch,csv,time
from pathlib import Path
from torch import nn
from extract import check
check()
root=Path(__file__).resolve().parent
old=set((root/'old_hashes.txt').read_text().split())
out=root/'runs'
out.mkdir(exist_ok=False)
os.chdir(root.parent / 'cross_domain_v2_20261217/replay')
extroot=Path('../../unseen_generator_test_features_20261218')
extra=list(csv.DictReader((extroot/'test_index.csv').open()))
keep=np.array([a['sha256'] not in old for a in extra])
assert sum(keep)==1959
torch.set_num_threads(4)
def sources(s):
 return np.array([r['source'] for r in csv.DictReader(open('indices/'+s+'.csv'))])
tr,va,te=map(sources,['train','val','test'])
tr=np.r_[tr,np.repeat('sd15',1500)]
te=np.r_[te,np.array([a['source'] for a in extra])[keep]]
heads=['final_raw','layer19','fusion']
def read(s,v):
 a=np.load('features/'+s+'_'+v+'.npz')
 if s=='train':
  ext=np.load('../../sd15_e3_train_features_20261217/train_'+v+'.npz')
  new=np.load(root/'bank'/f'train_{v}.npz')
  a={k:np.concatenate([a[k],ext[k],new[k]]) for k in ['final_raw','layer19_raw']}
 if s=='test':
  new=np.load(extroot/f'test_{v}.npz')
  a={k:np.concatenate([a[k],new[k][keep]]) for k in ['final_raw','layer19_raw']}
 b=a['layer19_raw'].astype('f')
 return torch.from_numpy(a['final_raw'].astype('f')),torch.from_numpy(18*b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-12))
def bank(s):
 return [torch.stack(i) for i in zip(*(read(s,v) for v in ['original','jpeg80','resize50']))]
X=bank('train')
V=[a[:,va=='imdb'] for a in bank('val')]
T=[torch.stack(i) for i in zip(read('test','O'),read('test','U'))]
def model(h,seed,ids,d):
 torch.manual_seed(seed)
 m=nn.Sequential(nn.Linear(X[h].size(-1),256),nn.ReLU(),nn.Linear(256,1))
 if d:
  m.load_state_dict(torch.load(f'weights/{d}_E3_{heads[h]}_seed{seed}_epoch100.pt',weights_only=True,map_location='cpu')['state'])
 else:
  x=X[h][:,ids];n=len(ids)
  y=torch.tensor(np.isin(np.r_[tr,np.repeat('sdxl',1500)][ids],['stargan','vqgan','sd15','sdxl']),dtype=torch.float)
  opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
  sh=torch.Generator().manual_seed(seed);au=torch.Generator().manual_seed(seed+10000)
  for _ in range(100):
   a=x[torch.randint(0,3,(n,),generator=au),torch.arange(n)]
   for j in torch.randperm(n,generator=sh).split(256):
    m.zero_grad(set_to_none=True)
    nn.functional.binary_cross_entropy_with_logits(m(a[j]).squeeze(1),y[j]).backward()
    opt.step()
  torch.save(m.state_dict(),out/f'{current}_{seed}_{h}.pt')
 return m.eval()
def auc(r,f):
 a=np.sort(r)
 return (a.searchsorted(f)+a.searchsorted(f,'right')).mean()/2/len(r)
def run(name,seed,ids,d=None):
 t=time.time()
 ms=[model(h,seed,ids,d) for h in range(2)]
 def pred(xx):
  with torch.no_grad():return np.stack([m(a).numpy()[...,0].astype(float) for m,a in zip(ms,xx)])
 v=pred(V);z=pred(T)
 q,mid,u=np.percentile(v,[25,50,75],axis=(1,2),keepdims=True)
 def fuse(a):return np.concatenate([a,((a-mid)/(u-q)).mean(0,keepdims=True)])
 v,z=map(fuse,[v,z])
 cut=np.nextafter(np.sort(v,axis=2)[:,:,-11].max(1),np.inf)
 np.savez(out/f'{name}_{seed}.npz',val=v,test=z,cut=cut,ids=ids)
 for h,head in enumerate(heads):
  for i,view in enumerate('OU'):
   a=z[h,i]
   for r in ['imdb','ffhq','celeba']:
    for f in ['sd15','palette','stargan','vqgan','stylegan3','flux1_dev','flux1_pro','sdxl']:
     b,c=a[te==r],a[te==f]
     writer.writerow([name,seed,head,view,r,f,auc(b,c),np.mean(b>=cut[h]),np.mean(c>=cut[h])])
 file.flush()
 print(name,seed,round(time.time()-t,2),flush=True)
file=open(out/'results.csv','w',newline='')
writer=csv.writer(file);writer.writerow('model seed head view real fake auc fpr tpr'.split())

base=np.load('features/train_original.npz')['vqgan']

nx=len(X[0][0])-6000
for seed in range(3):
 rng=np.random.default_rng(4220+seed)
 g={s:rng.permutation(np.where(tr==s)[0]) for s in np.unique(tr)}
 xl=np.random.default_rng(8420+seed).permutation(np.arange(6000,6000+nx))
 configs={'M0':base}
 for name,k in [('M1',750),('M2',500)]:
  ids=base.copy()
  ids[tr[base]=='vqgan']=rng.permutation(np.concatenate([g[s][:k] for s in ['vqgan','stargan','sd15'][:1500//k]]))
  configs[name]=ids
 if nx==1500:
  ids=base.copy();ids[tr[base]=='vqgan']=xl
  configs['M3']=ids
 ids=configs['M2'].copy();ids[tr[ids]=='sd15']=xl[:500];configs['M4']=ids
 for current,ids in configs.items():
  assert len(np.unique(ids))==3000
  run(current,seed,ids,'vqgan' if current=='M0' else None)
file.close()
