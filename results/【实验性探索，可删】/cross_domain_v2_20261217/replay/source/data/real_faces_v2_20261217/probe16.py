"""Generate the 16-image cross-machine reference. Requires the project's CLIP runtime and weights."""
from pathlib import Path
import sys,hashlib,json,csv,io,os
import numpy as np
import torch
from PIL import Image,ImageOps
import PIL
P=Path(__file__).resolve().parent
ROOT=P.parents[1];W=ROOT/'tmp/ablation_rerun'
sys.path.insert(0,str(W))
from face_detection import common
from face_detection.clip_layers import IntermediateCLIP
def digest(data):return hashlib.sha256(data).hexdigest()
def unified(im):
    x=ImageOps.fit(im.convert('RGB'),(192,192),method=Image.Resampling.BICUBIC,centering=(0.5,0.5))
    b=io.BytesIO();x.save(b,format='JPEG',quality=90,subsampling=2);b.seek(0)
    with Image.open(b) as y:return y.convert('RGB')
@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    common.configure_weights(W/'weights')
    assert common.backbone_digest()==json.loads((P/'audit/environment.json').read_text())['clip_sha256']
    with (P/'probe16_ids.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==16
    model,size=common.load_backbone(common.select_device('cuda'))
    assert size==224
    encoder=IntermediateCLIP(model);process=common.build_preprocess(224)
    native=[]
    for r in rows:
        x=(ROOT/r['relative_path']).read_bytes();assert digest(x)==r['sha256']
        with Image.open(io.BytesIO(x)) as im:native.append(im.convert('RGB'))
    outputs={'ids':np.array([r['image_id'] for r in rows])}
    logs=[]
    for v,images in [('O',native),('U',[unified(im) for im in native])]:
        x=torch.stack([process(im) for im in images]).cuda()
        raw,z=encoder(x)
        torch.testing.assert_close(z,model.encode_image(x),atol=.002,rtol=.002)
        l19=raw[:,18,:]
        assert torch.isfinite(z).all() and torch.isfinite(l19).all()
        outputs[v+'_final']=z.cpu().numpy()
        outputs[v+'_layer19_raw']=l19.cpu().numpy()
        outputs[v+'_layer19_norm']=(18*l19/l19.norm(dim=1,keepdim=True).clamp_min(1e-12)).cpu().numpy()
        for r,im in zip(rows,images):
            logs.append(dict(view=v,image_id=r['image_id'],sha256=r['sha256'],width=im.width,height=im.height,rgb_sha256=digest(im.tobytes())))
    target=P/'probe16_features.npz';np.savez_compressed(target,**outputs)
    with (P/'probe16_pixels.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(logs[0]),lineterminator='\n');w.writeheader();w.writerows(logs)
    rec=dict(batch=16,views=['O','U'],device=torch.cuda.get_device_name(),torch=torch.__version__,Pillow=PIL.__version__,np_version=np.__version__,
             parameters='ImageOps.fit center (0.5,0.5) BICUBIC 192x192 JPEG90 subsampling=2; hash decoded RGB bytes only',
             clip_sha256=common.backbone_digest(),code_sha256=digest(Path(__file__).read_bytes()),feature_file_sha256=digest(target.read_bytes()),
             status='one-machine reference only; no logits or test fitting')
    (P/'probe16_protocol.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf-8')
    print('Verified 16 probes x original and uniform, output keys',list(outputs))
if __name__=='__main__':main()

