"""Check GPU feature extraction against the independently saved CPU pilot."""
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]/'source'))
from face_detection import common
from face_detection.clip_layers import IntermediateCLIP


def main():
    torch.set_num_threads(4)
    assert torch.backends.mps.is_available()
    common.configure_weights(OUT.parents[3]/'AI-Face-FairnessBench/weights/univfd')
    rows=list(csv.DictReader((OUT.parent/'sample_manifest.csv').open()))
    model,npx=common.load_backbone('mps');encoder=IntermediateCLIP(model)
    preprocess=common.build_preprocess(npx)
    images=[]
    for r in rows[:16]:
        with Image.open(OUT.parents[3]/'midterm/01期中数据集'/r['path']) as im:
            images.append(preprocess(im.convert('RGB')))
    result=[]
    with torch.inference_mode():
        first=torch.stack(images[:8]).to('mps')
        layers,final=encoder(first);torch.mps.synchronize()
        old=np.load(OUT.parent/'features/original/0000.npz')
        for name,new in [('layers',layers),('final',final)]:
            x=old[name].astype(np.float32).reshape(8,-1);y=new.cpu().numpy().reshape(8,-1)
            cosine=np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
            assert cosine.min()>.99999,(name,cosine.min())
            result.append(dict(representation=name,min_cosine=float(cosine.min()),max_error=float(np.abs(x-y).max())))
        timings=[]
        for size in [8,16]:
            batch=torch.stack(images[:size]).to('mps')
            encoder(batch);torch.mps.synchronize()
            start=time.monotonic()
            for _ in range(4):encoder(batch)
            torch.mps.synchronize()
            seconds=(time.monotonic()-start)/4
            timings.append(dict(batch_size=size,seconds_per_batch=seconds,seconds_per_image=seconds/size))
    report=dict(device='mps',float32_compute=True,passed=True,parity=result,timings=timings)
    (OUT/'device_benchmark.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
