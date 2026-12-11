"""Small frozen-CLIP Linear training control: original-only vs JPEG80-only."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'audit_fusion'))
import diagnose as audit
from face_detection import train


def main():
    protocol=dict(
        aim='Test whether forcing every training view through JPEG80 changes cross-generator generalization.',
        training_views=['original','jpeg80'],heads=['linear'],tasks=['stargan','vqgan'],seeds=[0,1,2],
        fixed='original data selection, optimizer, 100 epochs, val three views, checkpoint selection; reuse verified historical final CLIP caches',
        primary='source validation threshold; add shared validation-real 1%/5% rules',
        baseline='existing mixed3 Linear checkpoints',
        limitation='JPEG80 re-encoding is not full de-biasing; original resolution, earlier JPEG traces and content persist. Changes training augmentation, not a reproduction of B-Free.',
        threshold_and_model_selection_use_test=False,
    )
    (OUT/'jpeg_control_protocol.json').write_text(json.dumps(protocol,indent=2))
    run_root=OUT/'jpeg_control_runs'
    for task in ['stargan','vqgan']:
        for augmentation in ['original','jpeg80']:
            directories=[run_root/task/'linear'/augmentation/f'seed{s}' for s in [0,1,2]]
            assert not any(p.exists() for p in directories),'Use a new output or inspect a partial run before resuming'
            sys.argv=['train','--head','linear','--task',task,'--augmentation',augmentation,
                '--data-root',str(audit.DATA),'--feature-root',str(audit.CACHE),
                '--weights-dir',str(audit.ROOT.parent/'AI-Face-FairnessBench/weights/univfd'),
                '--out-root',str(run_root),'--threads','4']
            train.main()
    common=audit.common
    manifest={s:common.read_rows(audit.DATA,s) for s in ['train','val','test']}
    vf={c:common.load_features(audit.CACHE,audit.DATA,'val',c) for c in common.MODEL_SELECT_CONDITIONS}
    tf={c:common.load_features(audit.CACHE,audit.DATA,'test',c) for c in common.TEST_CONDITIONS}
    result=[];score_rows=[]
    for task in ['stargan','vqgan']:
        vi=audit.task_indices(manifest['val'],task,'val')
        for augmentation in ['original','jpeg80','mixed3']:
            root=run_root if augmentation!='mixed3' else audit.BASE/'runs'
            for seed in [0,1,2]:
                directory=root/task/'linear'/augmentation/f'seed{seed}'
                cp=torch.load(directory/'head.pt',weights_only=True,map_location='cpu')
                for split in ['train','val']:
                    ix=audit.task_indices(manifest[split],task,split)
                    assert cp[split+'_hashes']==[manifest[split][int(i)]['sha256'] for i in ix]
                model=audit.build_head('linear');model.load_state_dict(cp['state']);model.eval()
                val=[]
                for c in common.MODEL_SELECT_CONDITIONS:
                    with torch.inference_mode():s=model(torch.from_numpy(vf[c][vi])).squeeze(1).numpy()
                    for i,v in zip(vi,s):
                        r=manifest['val'][int(i)];val.append(dict(condition=c,image_id=r['sha256'],y_true=r['Target'],logit_fake=float(v)))
                cuts=audit.thresholds(val,float(cp['threshold_logit']))
                for target in [task,'vqgan' if task=='stargan' else 'stargan']:
                    ti=audit.test_indices(manifest['test'],target)
                    y=np.array([int(manifest['test'][int(i)]['Target']) for i in ti])
                    for condition in common.TEST_CONDITIONS:
                        with torch.inference_mode():s=model(torch.from_numpy(tf[condition][ti])).squeeze(1).numpy()
                        for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                            result.append(dict(task=task,head='linear',augmentation=augmentation,seed=seed,
                                checkpoint_epoch=cp['best_epoch'],test_fake_source=target,condition=condition,rule=rule,
                                threshold=cuts[rule],**audit.get_metrics(y,s,cuts[rule])))
                        # Preserve raw logits once; two source subsets share real images by design.
                        for i,v in zip(ti,s):
                            r=manifest['test'][int(i)]
                            score_rows.append(dict(task=task,augmentation=augmentation,seed=seed,test_fake_source=target,
                                condition=condition,image_id=r['sha256'],y_true=r['Target'],logit_fake=float(v)))
                print('Evaluated',task,augmentation,seed,flush=True)
    audit.write_csv(OUT/'jpeg_control_metrics.csv',result)
    import gzip
    with gzip.open(OUT/'jpeg_control_test_scores.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,list(score_rows[0]));w.writeheader();w.writerows(score_rows)
    overview=[]
    for task in ['stargan','vqgan']:
        target='vqgan' if task=='stargan' else 'stargan'
        for augmentation in ['original','jpeg80','mixed3']:
            for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                part=[r for r in result if (r['task'],r['augmentation'],r['rule'],r['test_fake_source'])==(task,augmentation,rule,target)]
                entry=dict(task=task,augmentation=augmentation,rule=rule,test_fake_source=target)
                for m in ['acc','ap','roc_auc','tpr','fpr','balanced_accuracy','f1']:
                    v=[np.mean([r[m] for r in part if r['seed']==seed]) for seed in [0,1,2]]
                    entry[m+'_mean']=float(np.mean(v));entry[m+'_std']=float(np.std(v,ddof=1))
                overview.append(entry)
    audit.write_csv(OUT/'jpeg_control_overview.csv',overview)
    (OUT/'jpeg_control_audit.json').write_text(json.dumps(dict(passed=True,new_training_runs=12,seeds=[0,1,2],
        train_selection_matches_main=True,feature_backbone_and_processing_verified=True,metrics_rows=len(result),
        fit_test=False,heads='Linear only; not a full twelve-configuration rerun'),indent=2))
    print('JPEG control complete',flush=True)


if __name__=='__main__':main()
