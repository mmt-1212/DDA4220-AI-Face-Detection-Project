"""Check official RINE parity and replay real images through the archived heads."""
import ast
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

OUT=Path(__file__).resolve().parent
LOCAL=OUT.parent
ROOT=LOCAL.parent
sys.path.insert(0,str(LOCAL/'source'))
from face_detection import common
from face_detection.clip_layers import IntermediateCLIP
from face_detection.models import RINE, MultiFeatureMLP, build_head, supervised_contrastive
torch.set_num_threads(4)
DATA=ROOT.parent/'midterm/01期中数据集'
PEER=ROOT/'results/multilayer_six_20261203'


def load_official():
    class DummyVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks=nn.ModuleList([nn.ModuleDict({'ln_2':nn.Identity()}) for _ in range(24)])
    class DummyCLIP(nn.Module):
        def __init__(self):super().__init__();self.visual=DummyVisual()
        def encode_image(self,x):
            for i,b in enumerate(self.visual.blocks):b['ln_2'](x[:,i,:].unsqueeze(0))
    clip=types.ModuleType('clip');clip.load=lambda *a,**k:(DummyCLIP(),None)
    sys.modules['clip']=clip
    spec=importlib.util.spec_from_file_location('official_rine',OUT/'official_rine/models.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    nodes=ast.parse((OUT/'official_rine/utils.py').read_text()).body
    loss=next(n for n in nodes if isinstance(n,ast.ClassDef) and n.name=='SupConLoss')
    namespace={'torch':torch,'nn':nn,'F':F}
    exec(compile(ast.Module(body=[loss],type_ignores=[]),'official_SupConLoss','exec'),namespace)
    return module.Model,namespace['SupConLoss']


def architecture_parity():
    Official,SupCon=load_official()
    torch.manual_seed(100)
    official=Official(('ViT-L/14',1024),2,256,'cpu')
    peer=RINE(1024,256)
    peer.load_state_dict({k.replace('head.','classifier.'):v for k,v in official.state_dict().items()})
    x=torch.randn(6,24,1024)
    result={}
    for train in [False,True]:
        official.train(train);peer.train(train)
        torch.manual_seed(77);a,z=official(x)
        torch.manual_seed(77);b,w=peer(x,return_embedding=True)
        result['training' if train else 'evaluation']=dict(logit_max_difference=float((a-b).abs().max().detach()),
                                                         embedding_max_difference=float((z-w).abs().max().detach()))
        torch.testing.assert_close(a,b,rtol=0,atol=0);torch.testing.assert_close(z,w,rtol=0,atol=0)
    labels=torch.tensor([0,0,0,1,1,1])
    z=torch.randn(6,256,requires_grad=True)
    reference=SupCon()(F.normalize(z,dim=1).unsqueeze(1),labels)
    actual=supervised_contrastive(z,labels)
    ga=torch.autograd.grad(reference,z,retain_graph=True)[0]
    gb=torch.autograd.grad(actual,z)[0]
    torch.testing.assert_close(reference,actual,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(ga,gb,rtol=1e-4,atol=1e-6)
    result['supcon_loss_difference']=float(abs(reference-actual).detach())
    result['supcon_gradient_max_difference']=float((ga-gb).abs().max())
    result['loss_note']='Peer divides the full official BCE-sum + 0.2*SupCon-mean objective by batch size; relative loss weighting retained.'
    mlp=MultiFeatureMLP(1024,256).eval()
    torch.testing.assert_close(mlp(x),mlp.classifier(mlp.project(x.mean(1))),rtol=1e-5,atol=1e-6)
    result['multi_mlp_note']='Linear projection before layer mean commutes with mean; there is no per-layer nonlinear transform before averaging.'
    print('Official architecture, dropout forward, contrastive loss and gradients: PASS',flush=True)
    return result


def native_intermediate(visual,images):
    """Independent path: native MultiheadAttention instead of peer SDPA reshape."""
    w=visual.state_dict()
    norm=lambda x,p:F.layer_norm(x,(1024,),w[p+'.weight'],w[p+'.bias'])
    x=F.conv2d(images,w['conv1.weight'],stride=14).flatten(2).transpose(1,2)
    x=torch.cat([w['class_embedding'].expand(len(images),1,1024),x],1)
    x=norm(x+w['positional_embedding'],'ln_pre').transpose(0,1)
    states=[]
    attention=nn.MultiheadAttention(1024,16,dropout=0,batch_first=False).eval()
    for i in range(24):
        p=f'transformer.resblocks.{i}.'
        attention.load_state_dict({k:w[p+'attn.'+k] for k in attention.state_dict()})
        v=norm(x,p+'ln_1');x=x+attention(v,v,v,need_weights=False)[0]
        v=norm(x,p+'ln_2');states.append(v[0])
        h=F.linear(v,w[p+'mlp.c_fc.weight'],w[p+'mlp.c_fc.bias'])
        h=h*torch.sigmoid(1.702*h)
        x=x+F.linear(h,w[p+'mlp.c_proj.weight'],w[p+'mlp.c_proj.bias'])
    return torch.stack(states,1),norm(x[0],'ln_post')@w['proj']


def replay_images():
    common.configure_weights(ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    model,npx=common.load_backbone('cpu');encoder=IntermediateCLIP(model)
    rows=common.read_rows(DATA,'test')
    selected=[]
    for source in ['imdb_wiki','STARGAN','taming_transformer_VQGAN']:
        selected.extend(sorted([r for r in rows if r['source']==source],key=lambda r:r['sha256'])[:2])
    conditions=['original','jpeg80','resize50']
    pre=common.build_preprocess(npx)
    metrics=[];replayed=[]
    features={}
    with torch.inference_mode():
        for c in conditions:
            batch=[]
            for r in selected:
                path=DATA/r['path'];assert common.file_digest(path)==r['sha256']
                with Image.open(path) as image:batch.append(pre(common.process(image.convert('RGB'),c)))
            images=torch.stack(batch)
            multi,final=encoder(images)
            canonical=model.encode_image(images)
            a=(final-canonical).abs().max().item()
            cosine=F.cosine_similarity(final,canonical,dim=1).min().item()
            torch.testing.assert_close(final,canonical,rtol=2e-3,atol=2e-3)
            native,nfinal=native_intermediate(model.visual,images)
            per_layer=(native-multi).abs().flatten(2).max(2).values.max(0).values
            torch.testing.assert_close(native,multi,rtol=2e-3,atol=2e-3)
            features[c]=multi.half().float()
            metrics.append(dict(condition=c,images=len(images),canonical_final_max_error=a,
                canonical_final_min_cosine=cosine,native_intermediate_max_error=float(per_layer.max()),
                native_per_layer_max_errors=per_layer.tolist()))
            print('Real-image CLIP parity:',c,metrics[-1],flush=True)
    del model,encoder
    for group,task,head in [(3,'both','multi_mlp'),(4,'both','rine'),(7,'stargan','multi_mlp'),
                             (8,'stargan','rine'),(11,'vqgan','multi_mlp'),(12,'vqgan','rine')]:
        z=zipfile.ZipFile(PEER/f'group-{group:02d}-{task}-{head}.zip')
        for seed in [0,1,2]:
            prefix=f'runs/{task}/{head}/mixed3/seed{seed}/'
            cp=torch.load(io.BytesIO(z.read(prefix+'head.pt')),weights_only=True,map_location='cpu')
            classifier=build_head(head,1024,256);classifier.load_state_dict(cp['state']);classifier.eval()
            wanted={r['sha256'] for r in selected}
            with z.open(prefix+'evaluation/predictions.csv') as file:
                historical={(r['condition'],r['image_id']):float(r['logit_fake'])
                    for r in csv.DictReader(io.TextIOWrapper(file)) if r['image_id'] in wanted and r['condition'] in conditions}
            with torch.inference_mode():
                for c in conditions:
                    score=classifier(features[c]).squeeze(1).numpy()
                    for row,value in zip(selected,score):
                        key=(c,row['sha256'])
                        if key not in historical:continue
                        old=historical[key]
                        replayed.append(dict(group=group,task=task,head=head,seed=seed,condition=c,
                            image_id=row['sha256'],y_true=row['Target'],replayed_logit=float(value),
                            archived_logit=old,absolute_difference=float(abs(value-old)),
                            replayed_prediction=int(value>=cp['threshold_logit']),
                            archived_prediction=int(old>=cp['threshold_logit'])))
    with (OUT/'sample_replay.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(replayed[0]));writer.writeheader();writer.writerows(replayed)
    result=dict(n_distinct_images=len(selected),n_image_versions=len(selected)*len(conditions),
        per_condition=metrics,n_head_logit_pairs=len(replayed),
        mean_absolute_logit_difference=float(np.mean([r['absolute_difference'] for r in replayed])),
        max_absolute_logit_difference=max(r['absolute_difference'] for r in replayed),
        prediction_disagreements=sum(r['replayed_prediction']!=r['archived_prediction'] for r in replayed),
        limitation='Paired extraction replay is sampled; CPU/library-version differences may change values. Original peer multi-layer cache not present.')
    return result


if __name__=='__main__':
    result=dict(architecture=architecture_parity())
    (OUT/'implementation_check.json').write_text(json.dumps(result,indent=2))
    result['image_replay']=replay_images()
    (OUT/'implementation_check.json').write_text(json.dumps(result,indent=2))
    print('Completed implementation checks',json.dumps(result['image_replay'],ensure_ascii=False),flush=True)
