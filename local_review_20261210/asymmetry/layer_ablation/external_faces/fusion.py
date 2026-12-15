from pathlib import Path
import csv,json,numpy as np,torch
from sklearn.metrics import roc_auc_score
out=Path(__file__).resolve().parent
p=out.parent
root=p.parents[3]
torch.set_num_threads(4)
def read(f):return list(csv.DictReader(f.open()))
def load(split,c):
 rows=read(root/'midterm/01期中数据集'/(split+'.csv'))
 parts=[]
 for folder in [root/'midterm/results/features',p/'features_multilayer']:
  key=split+'__'+c
  assert json.loads((folder/(key+'.ids.json')).read_text())['sha256']==[r['sha256'] for r in rows]
  parts.append(np.concatenate([a if a.ndim==2 else a[:,18] for a in (np.load(f,mmap_mode='r') for f in sorted(folder.glob(key+'__*.npy')))]).astype('float32'))
 return np.array([r['source'] if r['Target']=='1' else 'real' for r in rows]),parts
def predict(parts,models):
 a,b=parts
 return np.stack([m(torch.from_numpy(x)).detach().numpy().ravel().astype(float) for m,x in zip(models,[a,18*b/np.linalg.norm(b,axis=1,keepdims=True)])])
configs={}
for t in ['stargan','vqgan']:
 for k in range(3):
  models=[]
  for path,n in [(p/f'runs/{t}/final_768/raw/seed{k}/epoch100.pt',768),(p/f'single19/runs/{t}/single19/unit18/seed{k}/epoch100.pt',1024)]:
   m=torch.nn.Sequential(torch.nn.Linear(n,256),torch.nn.ReLU(),torch.nn.Linear(256,1))
   cp=torch.load(path,map_location='cpu',weights_only=True);m.load_state_dict(cp['state']);models.append(m.eval())
  configs[t,k]=models
v=[]
for c in ['original','jpeg80','resize50']:
 g,x=load('val',c)
 v.append([a[g=='real'] for a in x])
params={}
for key,models in configs.items():
 z=np.stack([predict(x,models) for x in v],axis=1)
 lo,med,hi=np.percentile(z,[25,50,75],axis=(1,2))
 scale=hi-lo
 fused=((z-med[:,None,None])/scale[:,None,None]).mean(0)
 cuts=np.nextafter(np.sort(np.concatenate([z,fused[None]]),axis=2)[:,:,-11].max(1),np.inf)
 params[key]=med,scale,cuts
results=[]
def evaluate(c,g,x,sources):
 for (t,k),models in configs.items():
  med,scale,cuts=params[t,k]
  z=predict(x,models)
  z=np.vstack([z,((z-med[:,None])/scale[:,None]).mean(0)])
  for source in sources:
   if source.lower().endswith(t):continue
   a=z[:,g=='real'];b=z[:,g==source]
   assert a.shape[1]==2000 and b.shape[1]
   for j,name in enumerate(['final_raw','layer19','fusion']):
    results.append(dict(train=t,seed=k,condition=c,source=source,model=name,threshold=cuts[j],tpr=np.mean(b[j]>=cuts[j]),fpr=np.mean(a[j]>=cuts[j]),auc=roc_auc_score(np.r_[np.zeros(len(a[j])),np.ones(len(b[j]))],np.r_[a[j],b[j]])))
for c in ['original','jpeg90','jpeg80','jpeg70','jpeg60','resize50','webp80','resize50_jpeg70']:
 g,x=load('test',c)
 evaluate(c,g,x,['STARGAN','taming_transformer_VQGAN'])
 if c=='original':
  d=np.load(out/'cache_pair_local/pair.npz')
  h=d['groups'].astype('<U20');h[~np.isin(h,['sd','palette'])]='commercial'
  e=d['x'].astype('float32')
  evaluate(c,np.concatenate([g[g=='real'],h]),[np.vstack([a[g=='real'],b]) for a,b in zip(x,[e[:,1024:],e[:,:1024]])],['sd','palette','commercial'])
with (out/'fusion_metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
for t,k in configs:
 if k:continue
 for source in sorted(set(r['source'] for r in results if r['train']==t)):
  print(t,source,[[round(100*np.mean([r[q] for r in results if r['train']==t and r['source']==source and r['model']==m]),2) for q in ['tpr','fpr','auc']] for m in ['final_raw','layer19','fusion']])
