"""Evaluate the explicitly selected StyleGAN3 file list against the 2,000 main reals."""
import hashlib
import io
import zipfile
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, CenterCrop, ToTensor, Normalize
from evaluate import (here, work, read, save, metrics, common, calibrate, features,
                      fused_scores, load_head, official_scores)
from face_detection import clip_layers

@torch.inference_mode()
def extract():
    torch.set_num_threads(6)
    common.configure_weights(work/'weights')
    names = (here/'style_selection.txt').read_text().splitlines()
    assert len(names)==len(set(names))==500
    archive = here/'style256.zip'
    if archive.stat().st_size==212307400:
        assert hashlib.md5(archive.read_bytes()).hexdigest()=='c33a5047ba26f9207e4fafb4af401bdf'
    else:
        assert (here/'style_manifest.csv').exists()
    used = {r['sha256'] for split in ('train','val','test') for r in read(work/'formal_data'/f'{split}.csv')}
    with zipfile.ZipFile(archive) as z:
        files = [z.read(name) for name in names]
    hashes = [hashlib.sha256(f).hexdigest() for f in files]
    assert len(set(hashes))==500 and not used.intersection(hashes)
    manifest = [dict(name=n,sha256=h) for n,h in zip(names,hashes)]
    if (here/'style_manifest.csv').exists():
        assert read(here/'style_manifest.csv')==manifest
    else:
        save('style_manifest.csv',manifest)
    model = clip_layers.IntermediateCLIP(common.load_backbone('cpu')[0])
    head = load_head(here/'model_4class_trainable.pth')
    prep = common.build_preprocess()
    crop = Compose([CenterCrop(224),ToTensor(),Normalize(
        (0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])
    cache = here/'style_cache'
    cache.mkdir(exist_ok=True)
    for c in common.TEST_CONDITIONS:
        path = cache/f'{c}.npz'
        if path.exists():
            assert np.array_equal(np.load(path)['ids'],hashes)
            continue
        all_layers,all_final,direct = [],[],[]
        for start in range(0,len(files),12):
            images = [common.process(Image.open(io.BytesIO(b)).convert('RGB'),c) for b in files[start:start+12]]
            layers,final = model(torch.stack([prep(im) for im in images]))
            all_layers.append(layers.half().numpy())
            all_final.append(final.half().numpy())
            raw,_ = model(torch.stack([crop(im) for im in images]))
            direct.extend(head(raw).flatten().tolist())
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp,ids=hashes,layers=np.concatenate(all_layers),final=np.concatenate(all_final),direct=direct)
        tmp.replace(path)
        print(c,'500',flush=True)

def probability(z):
    return torch.as_tensor(z,dtype=torch.float32).sigmoid().numpy()

@torch.inference_mode()
def score():
    params = calibrate()
    head = load_head(here/'model_4class_trainable.pth')
    rows = read(work/'formal_data/test.csv')
    results = []
    for c in common.TEST_CONDITIONS:
        ext = np.load(here/'style_cache'/f'{c}.npz')
        assert np.array_equal(ext['ids'],[r['sha256'] for r in read(here/'style_manifest.csv')])
        labels,x = features('test',c)
        x_real = [a[labels=='real'] for a in x]
        x_fake = [ext['final'].astype('float32'),ext['layers'].astype('float32')]
        assert len(x_real[0])==2000 and len(x_fake[0])==500
        for (train,seed),param in params.items():
            real,fake = fused_scores(param,x_real),fused_scores(param,x_fake)
            for name,a,b,cut in zip(['final_raw','layer19','fusion'],real,fake,param[-1]):
                results.append(dict(train=train,seed=seed,condition=c,source='stylegan3_256_supplement',
                                    model=name,threshold=cut,**metrics(a,b,cut)))
        parts = [np.load(here/'direct'/f'{c}_{i:05}.npz') for i in range(0,len(rows),240)]
        assert np.array_equal(np.concatenate([p['ids'] for p in parts]),[r['sha256'] for r in rows])
        real_logits = np.concatenate([p['logits'] for p in parts])[labels=='real']
        for name,a,b in [('rine_official',real_logits,ext['direct']),
                         ('rine_project',official_scores(head,x_real[1]),official_scores(head,x_fake[1]))]:
            results.append(dict(train='ProGAN4',seed='',condition=c,source='stylegan3_256_supplement',
                                model=name,threshold=0.,**metrics(probability(a),probability(b),0.5,strict=True)))
    assert len(results)==160
    save('style_metrics.csv',results)

if __name__=='__main__':
    extract()
    score()
