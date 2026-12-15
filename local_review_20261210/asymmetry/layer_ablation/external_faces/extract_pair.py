from pathlib import Path
import sys,csv,hashlib,numpy as np,torch
from PIL import Image
from sklearn.metrics import roc_auc_score
out=Path(__file__).resolve().parent
p=out.parent
root=p.parents[3]
sys.path.insert(0,str(p.parents[1]/'source'))
from face_detection import common,clip_layers
torch.set_num_threads(4)
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
base=root/'AI-Face-FairnessBench'
data=base/'dataset/friend_subset'
mid=root/'midterm/01期中数据集'
seen={r['sha256'] for split in ['train','val','test'] for r in read(mid/(split+'.csv'))}
items=[]
for name in ['commercial','sd','palette']:
 for r in read(data/(name+'.csv')):
  if r['Target']=='0':continue
  f=data/r['pkg_path']
  h=hashlib.sha256(f.read_bytes()).hexdigest()
  if h in seen:continue
  seen.add(h)
  items.append((f.parts[-2] if name=='commercial' else name,h,f))
groups=np.array([i[0] for i in items])
print(np.unique(groups,return_counts=True),flush=True)
cache=out/'cache_pair_local';cache.mkdir(exist_ok=True)
device='mps' if torch.backends.mps.is_available() else 'cpu'
print(device,flush=True)
common.configure_weights(base/'weights/univfd')
prep=common.build_preprocess()
model=None
xs=[]
with torch.inference_mode():
 for i in range(0,len(items),16):
  part=items[i:i+16]
  file=cache/(hashlib.sha256(''.join(a[1] for a in part).encode()).hexdigest()+'.npy')
  if not file.exists():
   if model is None:
    model=clip_layers.IntermediateCLIP(common.load_backbone(device)[0])

   batch=torch.stack([prep(Image.open(f).convert('RGB')) for _,_,f in part])
   layers,final=model(batch.to(device))
   x=torch.cat([layers[:,18],final],1).cpu().numpy().astype('float16')
   np.save(file,x)
  xs.append(np.load(file))
  if i%160==0:print(i,flush=True)
np.savez(cache/'pair.npz',x=np.concatenate(xs),groups=groups,ids=[a[1] for a in items])
