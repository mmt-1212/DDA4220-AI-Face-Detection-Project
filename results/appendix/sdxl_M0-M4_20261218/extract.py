from pathlib import Path
import hashlib,csv,sys,json
import numpy as np
from PIL import Image,ImageOps
import io
p=Path(__file__).resolve().parent.parent / Path('cross_domain_v2_20261217/replay')
e=Path(__file__).resolve().parent.parent / Path('unseen_generator_test_features_20261218')
s=Path(__file__).resolve().parent.parent / Path('sd15_e3_train_features_20261217')
out=Path(__file__).resolve().parent/'bank'
def rows(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def digest(b):return hashlib.sha256(b).hexdigest()
def unified(im):
 im=ImageOps.fit(im.convert('RGB'),(192,192),method=Image.Resampling.BICUBIC,centering=(.5,.5))
 buf=io.BytesIO();im.save(buf,format='JPEG',quality=90,subsampling=2)
 return Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
def check():
 ids=[a['sha256'] for a in rows(out/'index.csv')]
 assert len(set(ids))==len(ids) and len(ids) in (500,1500)
 for v in ('original','jpeg80','resize50'):
  b=np.load(out/f'train_{v}.npz')
  assert list(b['sha256'].astype(str))==ids
  for k,n in [('final_raw',768),('layer19_raw',1024)]:
   assert b[k].shape==(len(ids),n) and b[k].dtype==np.float16 and np.isfinite(b[k]).all()
 print('OK:',len(ids),'x 3')
if __name__=='__main__':
 if sys.argv[1]=='check':check();sys.exit()
 root=Path(sys.argv[1]);weights=Path(sys.argv[2])
 known={a['sha256'] for f in [e/'test_index.csv',s/'train_index.csv',*[p/'indices'/f'{v}.csv' for v in ['train','val','test']]] for a in rows(f)}
 labels=json.loads((root/'labels.json').read_text(encoding='utf-8-sig'))
 assert len(labels)==1920
 used=set();records=[]
 for i in np.random.default_rng(4220).permutation(len(labels)):
  a=labels[i];src=a['source_image'];name=Path(a['face_image']).name
  path=root/'imgs'/name
  if src in used or not path.is_file():continue
  b=path.read_bytes();h=digest(b)
  if h in known:continue
  with Image.open(io.BytesIO(b)) as im:im.load()
  used.add(src);known.add(h);records.append((name,src,h))
  if len(records)==1500:break
 assert len(records)>=500,len(records)
 if len(records)<1500:
  assert '--m4-only' in sys.argv, 'Need 1500 or explicitly use --m4-only'
  records=records[:500]
 if sys.argv[-1]=='dry':print(len(records),'eligible');sys.exit()
 import torch
 sys.path.insert(0,str((p/'source/tmp/ablation_rerun').resolve()))
 from face_detection import common
 from face_detection.clip_layers import IntermediateCLIP
 common.configure_weights(weights)
 assert common.backbone_digest()=='b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836'
 model,size=common.load_backbone(common.select_device('cuda'))
 assert size==224
 encode=IntermediateCLIP(model);prep=common.build_preprocess(size)
 out.mkdir(exist_ok=True)
 with (out/'index.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['filename','source_image','sha256']);w.writerows(records)
 with torch.inference_mode():
  for v in ['original','jpeg80','resize50']:
   pieces=[]
   for i in range(0,len(records),8):
    xx=[]
    for name,src,h in records[i:i+8]:
     b=(root/'imgs'/name).read_bytes();assert digest(b)==h
     xx.append(prep(common.process(unified(Image.open(io.BytesIO(b))),v)))
    raw,final=encode(torch.stack(xx).cuda())
    pieces.append(torch.cat([final,raw[:,18,:]],1).half().cpu().numpy())
    if i%200==0:print(v,i,flush=True)
   x=np.vstack(pieces)
   np.savez_compressed(out/f'train_{v}.npz',final_raw=x[:,:768],layer19_raw=x[:,768:],sha256=np.array([a[2] for a in records]))
 check()
