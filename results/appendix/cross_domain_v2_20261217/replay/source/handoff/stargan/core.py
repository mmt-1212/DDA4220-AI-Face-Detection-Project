"""Shared protocol, manifest checks and reproducible input cache for direction A."""
import sys,os,csv,hashlib,json,time,io,shutil
from pathlib import Path
from collections import Counter
from itertools import product
import numpy as np
import torch,PIL
from PIL import Image
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];W=ROOT/'tmp/ablation_rerun'
DATA=ROOT/'data/real_faces_v2_20261217';TEMP=ROOT/'tmp/stargan_v2_20261217'
CK=HERE/'checkpoints'
for dr in (TEMP,CK):dr.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(W),str(DATA)]
from face_detection import common
from face_detection.clip_layers import IntermediateCLIP
from face_detection.models import build_head
from run_controls import normalize,fit_head,read_head,scores_for,target_threshold
from probe16 import unified
torch.set_num_threads(4)
common.configure_weights(W/'weights')
TASK='stargan';SEEDS=(0,1,2);ARMS=('E0','E1','E2','E3');BRANCHES=('final_raw','layer19')
VIEWS=('original','jpeg80','resize50')
REALS=('imdb','ffhq','celeba');FAKES=('vqgan','sd15')
assert tuple(common.MODEL_SELECT_CONDITIONS)==VIEWS and tuple(common.TRAIN_CONDITIONS)==VIEWS
assert common.HP==dict(lr=.001,weight_decay=.0001,batch_size=256,epochs=100)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(f):
    with f.open('rb') as h:
        a=hashlib.sha256()
        for block in iter(lambda:h.read(2**20),b''):a.update(block)
        return a.hexdigest()
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def save(f,rows):
    assert rows
    tmp=f.with_suffix(f.suffix+'.part')
    with tmp.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    tmp.replace(f)
def js(f,d):
    t=f.with_suffix('.part');t.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');t.replace(f)
def waitfor(f):
    for _ in range(2400):
        if f.is_file():return
        time.sleep(4)
    raise TimeoutError(f)
def atom(f,**d):
    t=f.with_suffix('.part.npz');np.savez(t,**d);t.replace(f)
def hashes(rows):return [r['sha256'] for r in rows]
def orderhash(rr):return sha(''.join(hashes(rr)).encode())
def gather():
    assert digest(DATA/'shared_manifest.csv')=='7d88da26a2b3c4acc753a7f4534044d19171b367a39834abf6390e7b456ac24b'
    meta=json.loads((DATA/'verification.json').read_text())
    assert meta['verification']=='passed' and meta['selected_matches_to_prior_ffhq']==0
    rows=read(DATA/'shared_manifest.csv')
    assert len(set(hashes(rows)))==len(rows)==13250
    assert not set(hashes(rows)).intersection((DATA/'prior_ffhq_sha256.txt').read_text().splitlines())
    assert common.backbone_digest()==json.loads((DATA/'probe16_protocol.json').read_text())['clip_sha256']
    originals=json.loads((DATA/'audit/environment.json').read_text())['manifests']
    for split,hash_value in originals.items():assert digest(W/'data'/(split+'.csv'))==hash_value
    t={}
    for a in ARMS:
        t[a]=sorted([r for r in rows if r['split']=='train' and r['source'] in ('imdb','ffhq','stargan') and a in r['experiments']],key=lambda r:int(r['original_position']))
        assert len(t[a])==3000 and sum(int(r['label']) for r in t[a])==1500
    assert t['E1']==t['E0'] and t['E2']==t['E3']
    assert [r['original_position'] for r in t['E2']]==[r['original_position'] for r in t['E0']]
    assert hashes(t['E0'])==[r['sha256'] for r in read(ROOT/'output/planned_experiments_20261216/training_manifest.csv') if r['train']==TASK]
    assert sorted(r['sha256'] for r in t['E2'] if r['source']=='imdb')==sorted(r['sha256'] for r in t['E0'] if r['source']=='imdb')[:750]
    t['base']=t['E0'];t['add']=[r for r in t['E2'] if r['source']=='ffhq']
    t['cal']=[r for r in rows if r['split']=='val' and r['source']=='imdb']
    t['valfake']=[r for r in rows if r['split']=='val' and r['source']=='stargan']
    assert [len(t[k]) for k in ('add','cal','valfake')]==[750,1000,500]
    for src,n in zip(REALS+FAKES,(2000,500,1000,1000,500)):
        t[src]=[r for r in rows if r['split']=='test' and r['source']==src]
        assert len(t[src])==n and all(int(r['label'])==int(src in FAKES) for r in t[src])
    t['other']=t['imdb']+t['vqgan']+t['sd15']+t['ffhq']
    t['tests']=t['other']+t['celeba']
    assert len(set(hashes(t['tests']+t['cal']+t['valfake']+t['base']+t['add'])))==10250
    return t
def feature_jobs():
    for k,b in [('add','O'),('base','U'),('add','U')]:
        for c in VIEWS:yield k,b,c
    for k,b in [('ffhq','O'),('other','U'),('celeba','O'),('celeba','U')]:yield k,b,'original'
def name(k,b,c):return TEMP/f'{k}_{b}_{c}.npz'
def signature(rows,b,c):
    v=[b,c,'192center_BICUBIC_JPEG90_ss2',PIL.__version__,torch.__version__,common.backbone_digest(),24,
       digest(DATA/'probe16.py'),digest(W/'face_detection/common.py'),digest(W/'face_detection/clip_layers.py'),digest(HERE/'extract.py'),digest(HERE/'core.py'),orderhash(rows)]
    return sha(json.dumps(v).encode())
def fetch(path,sig,rows):
    with np.load(path,allow_pickle=False) as f:
        assert f['signature'].item()==sig and f['sha256'].tolist()==hashes(rows)
        val=f['features']
    assert val.shape==(len(rows),1792) and val.dtype==np.float16 and np.isfinite(val).all()
    return val
def get(t,k,b,c):
    f=name(k,b,c);waitfor(f)
    return fetch(f,signature(t[k],b,c),t[k])
def pair(x):return x[:,:768].astype(np.float32),normalize(x[:,768:])

