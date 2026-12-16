"""Matched augmentation and cutoff controls. Run from workspace with the existing CLIP cache."""
import sys, csv, json, gzip, hashlib, os
from pathlib import Path
import numpy as np
import torch
base=Path(os.getenv('DDA_WORKSPACE', '.')).resolve()
sys.path.insert(0,str(base/'local_review_20261210/source'))
sys.path.insert(0,str(base/'tmp/ablation_rerun'))
from face_detection import common
from face_detection.metrics import write_csv
from face_detection.models import build_head
from face_detection.tasks import check_disjoint,task_indices,test_indices
from face_detection.train import epoch_matrix, scores_from
from face_detection.metrics import binary_metrics
from sklearn.metrics import roc_curve
from torch.nn.functional import binary_cross_entropy_with_logits
from collections import Counter
ROOT=base/'tmp/ablation_rerun'
CACHE=ROOT/'cache'
DATA=ROOT/'data'
RESULTS=base/'output/planned_experiments_20261216'
DIRECTIONS={'stargan':'vqgan','vqgan':'stargan'}
SELECTION_SEED=20261201
from face_detection.tasks import source_kind
def restore(path,width):
    model=build_head('mlp',width)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])
    return model.eval()
def read_head(t,b,k):
    return restore(base/'output/ablation_rerun_20261211/heads'/f'{t}-{b}-seed{k}-epoch100.pt',768 if b=='final_raw' else 1024)
def get_head(t,a,k):
    return restore(RESULTS/'heads'/f'{t}_{a}_seed{k}_epoch100.pt',1024)

def normalize(features):
    features = features.astype(np.float32, copy=False)
    return np.ascontiguousarray(
        18 * features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-12)
    )

def fit_head(views, labels, seed, augmentation="mixed3"):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    augment = torch.Generator().manual_seed(seed + 10000)
    head = build_head("mlp", views["original"].shape[-1])
    opt = torch.optim.AdamW(head.parameters(), lr=common.HP["lr"],
                            weight_decay=common.HP["weight_decay"])
    for _ in range(common.HP["epochs"]):
        epoch = epoch_matrix(views, augmentation, augment)
        for idx in torch.randperm(len(labels), generator=shuffle).split(common.HP["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = binary_cross_entropy_with_logits(head(epoch[idx]).squeeze(1), labels[idx])
            loss.backward()
            opt.step()
    return head.eval()

def target_threshold(scores, percent):
    """Lowest shared threshold allowing at most floor(n*percent/100) real errors per condition."""
    bounds = []
    for condition in common.MODEL_SELECT_CONDITIONS:
        ordered = np.sort(scores[condition])
        allowed = len(ordered) * percent // 100
        bounds.append(np.nextafter(ordered[-allowed - 1], np.inf))
    return max(bounds)

def scores_for(head, features):
    return scores_from(head, torch.from_numpy(np.asarray(features)))

def layer19(split, condition):
    return normalize(common.load_features(CACHE, DATA, split, condition, multilayer=True)[:, 18, :])

def selection(rows):
    labels = np.array([int(r["Target"]) for r in rows])
    subsets = {s: task_indices(rows, s, "train", SELECTION_SEED) for s in DIRECTIONS}
    reals = [idx[labels[idx] == 0] for idx in subsets.values()]
    if not np.array_equal(*reals) or len(reals[0]) != 1500:
        raise RuntimeError("Single-source arms differ in their real training images")
    rng = np.random.default_rng(SELECTION_SEED)
    picks = [rng.choice(idx[labels[idx] == 1], 750, replace=False) for idx in subsets.values()]
    subsets["joint"] = np.sort(np.concatenate([reals[0], *picks]))
    expected = dict(stargan=Counter(real=1500, stargan=1500), vqgan=Counter(real=1500, vqgan=1500),
                    joint=Counter(real=1500, stargan=750, vqgan=750))
    for name, ids in subsets.items():
        actual = Counter(source_kind(rows[i]["source"]) if labels[i] else "real" for i in ids)
        if actual != expected[name]:
            raise RuntimeError(f"Wrong training counts for {name}: {actual}")
    return labels, subsets

def metrics(real, positive, cutoff):
    scores = np.r_[real, positive]
    labels = np.r_[np.zeros(len(real), dtype=int), np.ones(len(positive), dtype=int)]
    fp, tp, _ = roc_curve(labels, scores, drop_intermediate=False)
    return dict(**binary_metrics(labels, scores, cutoff),
                TPR_at_test_FPR1=float(tp[fp <= .01].max()))

OUT=base/'output/final_evidence_20261216'
H=OUT/'heads'
H.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
common.configure_weights(ROOT/'weights')
def load(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows={s:common.read_rows(DATA,s) for s in ('train','val','test')}
check_disjoint(rows)
labels,subsets=selection(rows['train'])
branches=('final_raw','layer19')
arms=('original','jpeg80','resize50','mixed3')
views=common.MODEL_SELECT_CONDITIONS
train_manifest=load(RESULTS/'training_manifest.csv')
def features(s,c):
    return (common.load_features(CACHE,DATA,s,c),layer19(s,c))
def trained():
    nets={}; provenance=[]
    for a in arms:
        pair=features('train',a) if a!='mixed3' else None
        for t in DIRECTIONS:
            ids=subsets[t]; y=torch.tensor(labels[ids],dtype=torch.float32)
            sha=[rows['train'][i]['sha256'] for i in ids]
            assert len(sha)==3000 and y.sum()==1500 and sha==[r['sha256'] for r in train_manifest if r['train']==t]
            for seed in common.SEEDS:
                nets[t,a,seed]=[]
                for j,b in enumerate(branches):
                    origin='new'
                    if a=='mixed3':
                        net=read_head(t,b,seed);origin='previous mixed3'
                    elif a=='original' and j==1:
                        net=get_head(t,a,seed);origin='previous L19 original'
                    else:
                        dest=H/f'{t}_{a}_{b}_seed{seed}.pt'
                        if not dest.exists():
                            fixed=torch.from_numpy(pair[j][ids])
                            # fit_head reads "original" only to infer width, epoch_matrix selects a.
                            net=fit_head({'original':fixed,a:fixed},y,seed,augmentation=a)
                            temp=dest.with_suffix('.partial')
                            torch.save(dict(state=net.state_dict(),sha=sha,seed=seed,epochs=100,model=b,arm=a),temp)
                            temp.replace(dest)
                            print('Trained',t,a,b,seed,flush=True)
                        ck=torch.load(dest,map_location='cpu',weights_only=True)
                        assert ck['sha']==sha and ck['seed']==seed and ck['epochs']==100 and ck['model']==b and ck['arm']==a
                        net=build_head('mlp',pair[j].shape[1])
                        net.load_state_dict(ck['state']);net.eval()
                    nets[t,a,seed].append(net)
                    digest=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
                    provenance.append(dict(train=t,arm=a,seed=seed,branch=b,origin=origin,epoch=100,model_sha256=digest,ordered_train_sha256=hashlib.sha256(''.join(sha).encode()).hexdigest()))
    assert len(provenance)==48 and sum(i['origin']=='new' for i in provenance)==30
    write_csv(OUT/'training_heads.csv',provenance)
    return nets
def score():
    nets=trained()
    xval={v:features('val',v) for v in views}
    params={};cal=[]
    for (t,a,seed),heads in nets.items():
        vids=task_indices(rows['val'],t,'val')
        y=np.array([int(rows['val'][i]['Target']) for i in vids])
        assert len(y)==1500 and sum(y)==500
        raw=np.array([[scores_for(head,z[vids][y==0]) for z,head in zip(xval[v],heads)] for v in views]).transpose(1,0,2)
        known=np.array([[scores_for(head,z[vids][y==1]) for z,head in zip(xval[v],heads)] for v in views]).transpose(1,0,2)
        q1,mu,q3=np.percentile(raw,[25,50,75],axis=(1,2));scale=q3-q1
        assert raw.shape==(2,3,1000) and np.all(scale>0)
        cuts={}
        for mode in (('fusion','layer19') if a=='mixed3' else ('fusion',)):
            def combine(m):
                return ((m-mu[:,None,None])/scale[:,None,None]).mean(0) if mode=='fusion' else m[1]
            r=combine(raw);f=combine(known)
            bounds=dict(zip(views,r))
            vv=np.concatenate([r.ravel(),f.ravel()]); yy=np.r_[np.zeros(r.size),np.ones(f.size)]
            rules={'fpr1':target_threshold(bounds,1)}
            if a=='mixed3':
                rules.update(acc=common.best_threshold(yy,vv)[0],fpr5=target_threshold(bounds,5),zero=0.)
                if f.min()>r.max():rules['gap']=np.nextafter(r.max(),np.inf)
            for rule,cut in rules.items():
                cuts[mode,rule]=cut
                fprs=(r>=cut).mean(axis=1)
                if rule=='fpr1':assert max(fprs)<=.01
                cal.append(dict(train=t,arm=a,seed=seed,model=mode,rule=rule,threshold=cut,median_final=mu[0],median_l19=mu[1],iqr_final=scale[0],iqr_l19=scale[1],val_fpr_original=fprs[0],val_fpr_jpeg80=fprs[1],val_fpr_resize50=fprs[2],val_tpr=(f>=cut).mean()))
        params[t,a,seed]=(mu,scale,cuts)
    write_csv(OUT/'calibration.csv',cal)
    details=[]
    with gzip.open(OUT/'internal_scores.csv.gz','wt',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['train','arm','seed','condition','image_hash','label','score_final','score_l19','score_fusion'])
        for c in common.TEST_CONDITIONS:
            xs=features('test',c)
            for (t,a,seed),heads in nets.items():
                target=DIRECTIONS[t]
                ids=test_indices(rows['test'],target)
                y=np.array([int(rows['test'][i]['Target']) for i in ids]);assert y.sum()==1000 and len(y)==3000
                mu,scale,cuts=params[t,a,seed]
                s=np.stack([scores_for(net,z) for net,z in zip(heads,xs)])
                fused=((s-mu[:,None])/scale[:,None]).mean(0)
                w.writerows((t,a,seed,c,rows['test'][k]['sha256'],v,s[0,k],s[1,k],fused[k]) for k,v in zip(ids,y))
                for (mode,rule),cut in cuts.items():
                    values=(fused if mode=='fusion' else s[1])[ids]
                    q=metrics(values[y==0],values[y==1],cut)
                    details.append(dict(train=t,test=target,arm=a,seed=seed,condition=c,model=mode,rule=rule,threshold=cut,**q))
            print('Evaluated',c,flush=True)
    write_csv(OUT/'internal_metrics.csv',details)
    print('Done',len(details),'rows;',len(cal),'calibrations')
if __name__=='__main__':score()
