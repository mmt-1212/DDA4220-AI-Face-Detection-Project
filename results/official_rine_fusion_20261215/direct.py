"""Official ProGAN 4-class RINE inference. Run with local_review_20261210/source on PYTHONPATH."""
import csv
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, CenterCrop, ToTensor, Normalize
from face_detection import common, clip_layers
from face_detection.models import RINE

def load_head(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = RINE(1024, 1024)
    model.load_state_dict({k.replace("head.", "classifier."): v for k,v in state.items()})
    return model.eval()

@torch.inference_mode()
def run(data, weights, checkpoint, out):
    torch.set_num_threads(6)
    common.configure_weights(weights)
    head = load_head(checkpoint)
    backbone = clip_layers.IntermediateCLIP(common.load_backbone("cpu")[0])
    transform = Compose([CenterCrop(224), ToTensor(), Normalize(
        (0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])
    rows = list(csv.DictReader((data/"test.csv").open(encoding="utf-8-sig")))
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        assert hashlib.sha256((data/row["path"]).read_bytes()).hexdigest()==row["sha256"]
    for condition in common.TEST_CONDITIONS:
        for start in range(0,len(rows),240):
            file = out/f"{condition}_{start:05}.npz"
            part = rows[start:start+240]
            ids = [r["sha256"] for r in part]
            if file.exists():
                assert np.array_equal(np.load(file)["ids"],ids)
                continue
            logits = []
            for i in range(0,len(part),12):
                batch = []
                for row in part[i:i+12]:
                    with Image.open(data/row["path"]) as im:
                        batch.append(transform(common.process(im.convert("RGB"),condition)))
                layers,_ = backbone(torch.stack(batch))
                logits.extend(head(layers).flatten().tolist())
            assert np.isfinite(logits).all()
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp,ids=ids,logits=logits)
            tmp.replace(file)
            print(condition,start+len(part),flush=True)

if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
