"""Score archived CLIP features, replay fusion and evaluate direct RINE inference."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from direct import load_head, common

here = Path(__file__).resolve().parent
work = here.parent
torch.set_num_threads(4)
def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (here/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def metrics(real,fake,cut,strict=False):
    y = np.r_[np.zeros(len(real)),np.ones(len(fake))]
    z = np.r_[real,fake]
    compare = np.greater if strict else np.greater_equal
    fp = int(compare(real,cut).sum())
    tp = int(compare(fake,cut).sum())
    tn,fn = len(real)-fp,len(fake)-tp
    tpr,fpr = tp/len(fake),fp/len(real)
    f,t,_ = roc_curve(y,z,drop_intermediate=False)
    return dict(n_real=len(real),n_fake=len(fake),tp=tp,fp=fp,tn=tn,fn=fn,
                tpr=tpr,fpr=fpr,acc=(tp+tn)/len(y),balanced_accuracy=(1+tpr-fpr)/2,
                f1=2*tp/(2*tp+fp+fn),auc=roc_auc_score(y,z),ap=average_precision_score(y,z),
                roc_tpr_fpr1=t[f<=.01].max())

def features(split,c):
    rows = read(work/'formal_data'/f'{split}.csv')
    labels = np.array(['real' if r['Target']=='0' else r['source'] for r in rows])
    arrays = []
    for folder in [work/'historical_features_20261210/features',work/'formal_cache/features_multilayer']:
        key = f'{split}__{c}'
        assert json.loads((folder/f'{key}.ids.json').read_text())['sha256']==[r['sha256'] for r in rows]
        arrays.append(np.concatenate([np.load(p) for p in sorted(folder.glob(key+'__*.npy'))]).astype('float32'))
    return labels,arrays

def models(train,seed):
    paths = [work/f'dec10_fixed_baseline_mps/{train}/mlp/mixed3/seed{seed}/checkpoints/epoch-100.pt',
             here/f'e6/runs/{train}/single19/unit18/seed{seed}/epoch100.pt']
    result = []
    for path,n in zip(paths,[768,1024]):
        cp = torch.load(path,map_location='cpu',weights_only=True)
        assert cp['seed']==seed and cp['task']==train
        model = torch.nn.Sequential(torch.nn.Linear(n,256),torch.nn.ReLU(),torch.nn.Linear(256,1))
        model.load_state_dict(cp['state'])
        result.append(model.eval())
    return result

def predict(pair,x):
    a,b = x
    b = b[:,18]
    b = 18*b/np.linalg.norm(b,axis=1,keepdims=True)
    return np.stack([m(torch.from_numpy(z)).detach().numpy().ravel().astype(float) for m,z in zip(pair,[a,b])])

def calibrate():
    val = []
    for c in common.MODEL_SELECT_CONDITIONS:
        labels,x = features('val',c)
        val.append([a[labels=='real'] for a in x])
    params = {}
    for train in ['stargan','vqgan']:
        for seed in range(3):
            pair = models(train,seed)
            v = np.stack([predict(pair,x) for x in val],axis=1)
            assert v.shape==(2,3,1000)
            low,med,high = np.percentile(v,[25,50,75],axis=(1,2))
            scale = high-low
            fused = ((v-med[:,None,None])/scale[:,None,None]).mean(0)
            scores = np.concatenate([v,fused[None]])
            cuts = np.nextafter(np.sort(scores,axis=2)[:,:,-11].max(1),np.inf)
            assert ((scores>=cuts[:,None,None]).sum(2)<=10).all()
            params[train,seed] = pair,med,scale,cuts
    return params

def fused_scores(param,x):
    pair,med,scale,cuts = param
    z = predict(pair,x)
    return np.vstack([z,((z-med[:,None])/scale[:,None]).mean(0)])

def official_scores(head,layers):
    return torch.cat([head(b).ravel() for b in torch.from_numpy(layers).split(128)]).numpy()

def official_rows(mode,c,labels,scores):
    assert len(scores)==len(labels) and np.isfinite(scores).all()
    for source in ['STARGAN','taming_transformer_VQGAN']:
        real,fake = scores[labels=='real'],scores[labels==source]
        assert (len(real),len(fake))==(2000,1000)
        yield dict(protocol=mode,condition=c,source=source,threshold_logit=0,
                   **metrics(real,fake,0.5,strict=True))

@torch.inference_mode()
def evaluate():
    params = calibrate()
    head = load_head(here/'model_4class_trainable.pth')
    reference = {(r['train'],int(r['seed']),r['condition'],r['source'],r['model']):r for r in read(here/'reference.csv')}
    audit,results = [],[]
    for c in common.TEST_CONDITIONS:
        labels,x = features('test',c)
        scores = official_scores(head,x[1])
        results.extend(official_rows('project_clip',c,labels,torch.from_numpy(scores).sigmoid().numpy()))
        for (train,seed),param in params.items():
            source = 'STARGAN' if train=='vqgan' else 'taming_transformer_VQGAN'
            for name,z,cut in zip(['final_raw','layer19','fusion'],fused_scores(param,x),param[-1]):
                ref = reference[train,seed,c,source,name]
                stats = metrics(z[labels=='real'],z[labels==source],cut)
                row = dict(train=train,seed=seed,condition=c,source=source,model=name,threshold=cut,**stats)
                for key in ['threshold','tpr','fpr','auc']:
                    row[key+'_delta'] = row[key]-float(ref[key])
                audit.append(row)
    assert len(audit)==144
    save('fusion_replay.csv',audit)
    save('rine_project.csv',results)

def direct_results():
    rows = read(work/'formal_data/test.csv')
    labels = np.array(['real' if r['Target']=='0' else r['source'] for r in rows])
    results = []
    for c in common.TEST_CONDITIONS:
        parts = [np.load(here/'direct'/f'{c}_{i:05}.npz') for i in range(0,len(rows),240)]
        assert np.array_equal(np.concatenate([p['ids'] for p in parts]),[r['sha256'] for r in rows])
        z = np.concatenate([p['logits'] for p in parts]).astype('float32')
        results.extend(official_rows('official_center_crop',c,labels,torch.from_numpy(z).sigmoid().numpy()))
    save('rine_official.csv',results)

if __name__=='__main__':
    evaluate()
    direct_results()
