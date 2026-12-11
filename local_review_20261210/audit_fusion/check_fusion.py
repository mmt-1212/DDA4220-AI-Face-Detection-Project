"""Fixed equal-weight Linear/RINE score fusion, normalized on validation reals."""
from collections import defaultdict
import csv
import gzip
import io
import json
import zipfile

import numpy as np
import torch

from diagnose import OUT, ROOT, DATA, CACHE, PEER, BASE, common, build_head
from diagnose import task_indices, read_csv, zip_csv, write_csv, get_metrics, thresholds


def main():
    protocol=dict(models=['linear','rine'], weights=[0.5,0.5],
        normalization='(logit - median(validation real)) / IQR(validation real), pooled known three views',
        checkpoint='original validation-selected checkpoint; pair identical seed',
        tasks=['both','stargan','vqgan'],seeds=[0,1,2],
        threshold='maximum per-known-condition validation-real cutoff at 1% or 5% empirical FPR',
        retrained=False,fit_on_test=False,
        limitation='Exploratory follow-up on historically inspected test set; no new blind confirmation')
    (OUT/'fusion_protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(4)
    common.configure_weights(ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    original_val=common.read_rows(DATA,'val')
    validation_feature={c:common.load_features(CACHE,DATA,'val',c) for c in common.MODEL_SELECT_CONDITIONS}
    saved=defaultdict(list)
    with zipfile.ZipFile(PEER/'checkpoint_review_20261207/dda4220-checkpoint-review.zip') as z:
        with gzip.GzipFile(fileobj=io.BytesIO(z.read('validation_scores.csv.gz'))) as f:
            for r in csv.DictReader(io.TextIOWrapper(f)):
                if r['head']=='rine':saved[(r['task'],int(r['seed']))].append(r)
    metrics=[];parameters=[]
    for group,task in [(4,'both'),(8,'stargan'),(12,'vqgan')]:
        with zipfile.ZipFile(PEER/f'group-{group:02d}-{task}-rine.zip') as z:
            inds=task_indices(original_val,task,'val')
            for seed in [0,1,2]:
                directory=BASE/'runs'/task/'linear'/'mixed3'/f'seed{seed}'
                cp=torch.load(directory/'head.pt',weights_only=True,map_location='cpu')
                model=build_head('linear');model.load_state_dict(cp['state']);model.eval()
                val=[]
                for c in common.MODEL_SELECT_CONDITIONS:
                    with torch.inference_mode():score=model(torch.from_numpy(validation_feature[c][inds])).squeeze(1).numpy()
                    for i,s in zip(inds,score):
                        r=original_val[int(i)]
                        val.append(dict(condition=c,image_id=r['sha256'],y_true=r['Target'],logit_fake=float(s)))
                peer_val={(r['condition'],r['image_id']):r for r in saved[(task,seed)]}
                scalings=[]
                for v in [val,list(peer_val.values())]:
                    real=np.array([float(r['logit_fake']) for r in v if int(r['y_true'])==0])
                    median=float(np.median(real));iqr=float(np.quantile(real,.75)-np.quantile(real,.25))
                    assert iqr>0
                    scalings.append((median,iqr))
                def fused(a,b):
                    return 0.5*((float(a)-scalings[0][0])/scalings[0][1]+(float(b)-scalings[1][0])/scalings[1][1])
                combined=[]
                for r in val:
                    b=peer_val[(r['condition'],r['image_id'])];assert int(r['y_true'])==int(b['y_true'])
                    combined.append({**r,'logit_fake':fused(r['logit_fake'],b['logit_fake'])})
                # An arbitrary original cutoff is used only to call the shared helper.
                # Only the two predeclared real-FPR rules are evaluated below.
                cuts={k:v for k,v in thresholds(combined,0.0).items() if k.startswith('validation_real_fpr_')}
                parameters.append(dict(task=task,seed=seed,linear_median=scalings[0][0],linear_iqr=scalings[0][1],
                    rine_median=scalings[1][0],rine_iqr=scalings[1][1],**cuts))
                with (directory/'evaluation/predictions.csv').open() as f:base_test=read_csv(f)
                prefix=f'runs/{task}/rine/mixed3/seed{seed}/'
                peer_test={(r['condition'],r['image_id']):r for r in zip_csv(z,prefix+'evaluation/predictions.csv')}
                groups=defaultdict(list)
                for r in base_test:
                    b=peer_test[(r['condition'],r['image_id'])];assert int(r['y_true'])==int(b['y_true'])
                    groups[r['condition']].append((int(r['y_true']),fused(r['logit_fake'],b['logit_fake'])))
                for c,part in groups.items():
                    y,score=map(np.array,zip(*part))
                    for rule,cutoff in cuts.items():
                        metrics.append(dict(task=task,head='linear_rine_fusion',seed=seed,condition=c,
                                            rule=rule,threshold=cutoff,**get_metrics(y,score,cutoff)))
        print('Fusion complete:',task,flush=True)
    write_csv(OUT/'fusion_parameters.csv',parameters)
    write_csv(OUT/'fusion_metrics.csv',metrics)
    overview=[]
    for task in ['both','stargan','vqgan']:
        for rule in ['validation_real_fpr_1pct','validation_real_fpr_5pct']:
            selected=[r for r in metrics if (r['task'],r['rule'])==(task,rule)]
            entry=dict(task=task,head='linear_rine_fusion',rule=rule,n_seeds=3)
            for metric in ['acc','ap','roc_auc','tpr','fpr','balanced_accuracy','f1']:
                per_seed=[np.mean([r[metric] for r in selected if r['seed']==s]) for s in [0,1,2]]
                entry[metric+'_mean']=float(np.mean(per_seed));entry[metric+'_std']=float(np.std(per_seed,ddof=1))
            overview.append(entry)
    write_csv(OUT/'fusion_overview.csv',overview)
    print(json.dumps(overview,indent=2),flush=True)


if __name__=='__main__':main()
