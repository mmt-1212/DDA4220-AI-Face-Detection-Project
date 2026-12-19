"""Shared sample selection, checksum verification and CPU CLIP cache."""
from pathlib import Path
import csv,sys,hashlib,os,time
import numpy as np
from PIL import Image
import torch
O=Path(__file__).resolve().parent;R=O.parents[1];B=Path(os.getenv('DDA_ROOT','D:/DDA4220'))
sys.path.insert(0,str(R/'local_review_20261210/source'))
from face_detection.clip_layers import IntermediateCLIP
from face_detection.common import build_preprocess
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with (O/p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(i):return hashlib.sha256(('DDA4220-20261213-'+i).encode()).hexdigest()
W=next((B/'UnivFD_original_ViT-L14_weights').rglob('ViT-L-14.pt'))
P=next((B/'AI_Face_static_subset').rglob('sd.csv')).parent
seen={r['sha256'] for a in ['train','val','test'] for r in read(B/'data'/f'{a}.csv')}

def pilot_items():
    pool={};audit=[]
    for name in ['sd','palette','commercial']:
        rr=read(P/(name+'.csv'));n=0;reals=[]
        for r in rr:
            p=P/r['Image Path'];h=sha(p)
            if int(r['Target'])==0:reals.append(h);continue
            n+=1
            if h not in seen:pool.setdefault(name,{})[h]=p
        audit.append(dict(source=name,total=n,unique_eligible=len(pool[name]),real_overlap=sum(h in seen for h in reals)))
        seen.update(pool[name])
    print(audit,flush=True);save('external_audit.csv',audit)
    pool['real']={r['sha256']:B/'data'/r['path'] for r in read(B/'data/test.csv') if int(r['Target'])==0}
    items=[(name,h,ps[h]) for name,ps in pool.items() for h in sorted(ps,key=rank)[:64]]
    assert len(items)==256
    save('pilot_ids.csv',[dict(source=a,image_id=h) for a,h,p in items])
    return items

def extract(items):
    cache=O/'pilot_cache';cache.mkdir(exist_ok=True)
    transform=build_preprocess()
    feat=[];final=[];model=None;start=time.time()
    with torch.inference_mode():
        for i in range(0,len(items),8):
            part=items[i:i+8];dest=cache/(rank(''.join(h for a,h,p in part))+'.npz')
            if not dest.exists():
                if model is None:model=IntermediateCLIP(torch.jit.load(str(W),map_location='cpu').float().eval())
                images=[]
                for a,h,p in part:
                    assert sha(p)==h
                    with Image.open(p) as im:images.append(transform(im.convert('RGB')))
                x,z=model(torch.stack(images))
                np.savez(dest,x=x.half().numpy(),z=z.half().numpy())
            with np.load(dest) as d:
                feat.append(d['x']);final.append(d['z'])
            print(i+len(part),round(time.time()-start,1),flush=True)


    return torch.from_numpy(np.concatenate(feat)).float(), torch.from_numpy(np.concatenate(final)).float()
