"""Paired extraction for source-asymmetry diagnostics, with resumable shards."""
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

OUT = Path(__file__).resolve().parent
REVIEW = OUT.parents[1]
sys.path.insert(0, str(OUT.parent/'source'))
from face_detection import common
from face_detection.clip_layers import IntermediateCLIP

DATA = REVIEW.parent/'midterm/01期中数据集'
SOURCES = ['imdb_wiki', 'STARGAN', 'taming_transformer_VQGAN']
CONDITIONS = ['original', 'jpeg80', 'resize200', 'resize200_jpeg80']


def prepare():
    selected=[]
    for split,count in [('train',96),('val',48),('test',96)]:
        rows=common.read_rows(DATA,split)
        for source in SOURCES:
            group=defaultdict(list)
            for i,r in enumerate(rows):
                if r['source']==source:
                    group[r.get('source_group_id') or r['sha256']].append((i,r))
            rng=np.random.default_rng(20261210)
            keys=sorted(group)
            keys=[keys[int(i)] for i in rng.permutation(len(keys))[:count]]
            for key in keys:
                candidates=sorted(group[key],key=lambda pair:pair[1]['sha256'])
                index,row=candidates[int(rng.integers(len(candidates)))]
                selected.append(dict(split=split,manifest_index=index,**row))
    assert len(selected)==720
    path=OUT/'sample_manifest.csv'
    if path.exists():
        with path.open() as f:old=list(csv.DictReader(f))
        assert [r['sha256'] for r in old]==[r['sha256'] for r in selected]
    else:
        with path.open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,list(selected[0]));writer.writeheader();writer.writerows(selected)
    return selected


def process(image, condition):
    if condition.startswith('resize200'):
        image=image.resize((200,200),Image.Resampling.BICUBIC)
    if condition in ['jpeg80','resize200_jpeg80']:
        image=common.process(image,'jpeg80')
    return image


def main():
    torch.set_num_threads(4)
    common.configure_weights(REVIEW.parent/'AI-Face-FairnessBench/weights/univfd')
    selected=prepare()
    protocol=dict(n_images=720,counts_per_source=dict(train=96,val=48,test=96),
        sources=SOURCES,conditions=CONDITIONS,selection_seed=20261210,
        grouping='At most one image per supplied source group in each source/split; VQGAN has no identity grouping.',
        layers='24 CLS tokens at ln_2, 1024 channels; final ln_post+proj 768 channels',
        manipulation='2x2 factorial: resize to common 200x200 or keep native size, JPEG80 re-encode or keep original decoded pixels; then identical CLIP preprocessing',
        backbone_sha256=common.backbone_digest(),device='cpu',dtype='float32 compute, float16 saved',
        sample_ids=[r['sha256'] for r in selected],batch_size=8)
    (OUT/'extraction_protocol.json').write_text(json.dumps(protocol,indent=2))
    model,npx=common.load_backbone('cpu')
    encoder=IntermediateCLIP(model)
    preprocess=common.build_preprocess(npx)
    start=time.monotonic()
    with torch.inference_mode():
        for condition in CONDITIONS:
            directory=OUT/'features'/condition
            directory.mkdir(parents=True,exist_ok=True)
            for begin in range(0,len(selected),8):
                path=directory/f'{begin:04d}.npz'
                done=path.with_suffix('.json')
                part=selected[begin:begin+8]
                ids=[r['sha256'] for r in part]
                if path.exists() and done.exists():
                    info=json.loads(done.read_text())
                    assert info['ids']==ids and info['sha256']==common.file_digest(path)
                    continue
                batch=[]
                for r in part:
                    path_image=DATA/r['path']
                    assert common.file_digest(path_image)==r['sha256']
                    with Image.open(path_image) as im:
                        batch.append(preprocess(process(im.convert('RGB'),condition)))
                images=torch.stack(batch)
                intermediate,final=encoder(images)
                if begin==0 and condition=='original':
                    canonical=model.encode_image(images)
                    torch.testing.assert_close(final,canonical,rtol=2e-3,atol=2e-3)
                    (OUT/'extractor_parity.json').write_text(json.dumps(dict(max_error=float((canonical-final).abs().max())),indent=2))
                assert torch.isfinite(intermediate).all() and torch.isfinite(final).all()
                np.savez(path,layers=intermediate.half().numpy(),final=final.half().numpy())
                done.write_text(json.dumps(dict(ids=ids,sha256=common.file_digest(path))))
                if begin%80==0 or begin+8==len(selected):
                    print(condition,begin+len(part),'/',len(selected),'elapsed_seconds',round(time.monotonic()-start,1),flush=True)
    (OUT/'extraction_complete.json').write_text(json.dumps(dict(passed=True,n_images=720,image_versions=2880),indent=2))
    print('EXTRACTION COMPLETE',flush=True)


if __name__=='__main__':main()
