"""Audit known/unseen sources with the SAME archived heads, plus CLIP geometry."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'audit_fusion'))
import diagnose as a
from face_detection.models import build_head

NAMES = {'imdb_wiki':'real','STARGAN':'stargan','taming_transformer_VQGAN':'vqgan'}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def main():
    torch.set_num_threads(4)
    a.common.configure_weights(a.ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    rows = {s:a.common.read_rows(a.DATA,s) for s in ['train','val','test']}
    a.check_disjoint(rows)
    x = {s:a.common.load_features(a.CACHE,a.DATA,s,'original').astype(np.float32) for s in rows}
    sources = {s:np.array([NAMES[r['source']] for r in rows[s]]) for s in rows}
    geometry=[]; centers={}; angles=[]
    for split in rows:
        z=unit(x[split])
        centers[split]={name:z[sources[split]==name].mean(0) for name in ['real','stargan','vqgan']}
        for name,center in centers[split].items():
            part=z[sources[split]==name]
            distances=np.linalg.norm(part-center,axis=1)
            norms=np.linalg.norm(x[split][sources[split]==name],axis=1)
            geometry.append(dict(split=split,source=name,n=len(part),
                normalized_distance_to_own_center_mean=float(distances.mean()),
                normalized_distance_to_own_center_sd=float(distances.std(ddof=1)),
                raw_feature_norm_mean=float(norms.mean()),raw_feature_norm_sd=float(norms.std(ddof=1))))
        d=[centers[split][n]-centers[split]['real'] for n in ['stargan','vqgan']]
        angles.append(dict(split=split,cosine_star_real_vs_vq_real=float(unit(d[0])@unit(d[1])),
            star_real_center_distance=float(np.linalg.norm(d[0])),vq_real_center_distance=float(np.linalg.norm(d[1]))))
    a.write_csv(OUT/'final_feature_geometry.csv',geometry)
    a.write_csv(OUT/'final_center_angles.csv',angles)
    valx={c:a.common.load_features(a.CACHE,a.DATA,'val',c) for c in a.common.MODEL_SELECT_CONDITIONS}
    testx={c:a.common.load_features(a.CACHE,a.DATA,'test',c) for c in a.common.TEST_CONDITIONS}
    metrics=[]; quantiles=[]; alignment=[]
    for task in ['stargan','vqgan','both']:
        vi=a.task_indices(rows['val'],task,'val')
        for head in ['linear','mlp']:
            for seed in [0,1,2]:
                cp=torch.load(a.BASE/'runs'/task/head/'mixed3'/f'seed{seed}'/'head.pt',weights_only=True)
                model=build_head(head);model.load_state_dict(cp['state']);model.eval()
                val=[]
                with torch.inference_mode():
                    for c in a.common.MODEL_SELECT_CONDITIONS:
                        scores=model(torch.from_numpy(valx[c][vi])).squeeze(-1).numpy()
                        val += [dict(condition=c,y_true=rows['val'][int(i)]['Target'],logit_fake=float(v)) for i,v in zip(vi,scores)]
                cuts=a.thresholds(val,cp['threshold_logit'])
                real_scores=np.array([r['logit_fake'] for r in val if int(r['y_true'])==0])
                median=float(np.median(real_scores));iqr=float(np.subtract(*np.quantile(real_scores,[.75,.25])))
                for condition,features in testx.items():
                    with torch.inference_mode():scores=model(torch.from_numpy(features)).squeeze(-1).numpy()
                    for source in ['real','stargan','vqgan']:
                        part=scores[sources['test']==source]
                        q=np.quantile(part,[.01,.25,.5,.75,.99])
                        quantiles.append(dict(task=task,head=head,seed=seed,condition=condition,source=source,
                            **{k:float(v) for k,v in zip(['q01','q25','q50','q75','q99'],q)},
                            validation_real_median=median,validation_real_iqr=iqr,
                            standardized_test_median=float((q[2]-median)/max(iqr,1e-12)),
                            original_threshold=cp['threshold_logit'],fpr1_threshold=cuts['validation_real_fpr_1pct']))
                    for fake in ['stargan','vqgan']:
                        select=(sources['test']=='real')|(sources['test']==fake)
                        y=(sources['test'][select]==fake).astype(int)
                        for rule in ['original','validation_real_fpr_1pct']:
                            metrics.append(dict(task=task,head=head,seed=seed,condition=condition,test_fake=fake,
                                relation='seen' if fake==task or task=='both' else 'unseen',rule=rule,
                                epoch=cp['best_epoch'],**a.get_metrics(y,scores[select],cuts[rule])))
                # The local head gradient describes its scoring direction near mean real features.
                center=torch.tensor(x['train'][sources['train']=='real'].mean(0),requires_grad=True)
                gradient=torch.autograd.grad(model(center.unsqueeze(0)).sum(),center)[0].detach().numpy()
                rawreal=x['train'][sources['train']=='real'].mean(0)
                ds=x['train'][sources['train']=='stargan'].mean(0)-rawreal
                dv=x['train'][sources['train']=='vqgan'].mean(0)-rawreal
                alignment.append(dict(task=task,head=head,seed=seed,
                    gradient_cosine_star_real=float(unit(gradient)@unit(ds)),
                    gradient_cosine_vq_real=float(unit(gradient)@unit(dv)),
                    note='Local gradient at training real mean; a correlation, not a causal decomposition.'))
                print('FINAL',task,head,seed,flush=True)
    a.write_csv(OUT/'archived_head_metrics.csv',metrics)
    a.write_csv(OUT/'archived_head_score_quantiles.csv',quantiles)
    a.write_csv(OUT/'head_direction_alignment.csv',alignment)
    overview=[]
    for task in ['stargan','vqgan','both']:
        for head in ['linear','mlp']:
            for fake in ['stargan','vqgan']:
                for condition in ['original','eight_condition_mean']:
                    for rule in ['original','validation_real_fpr_1pct']:
                        part=[r for r in metrics if r['task']==task and r['head']==head and r['test_fake']==fake and r['rule']==rule and (condition=='eight_condition_mean' or r['condition']==condition)]
                        entry=dict(task=task,head=head,test_fake=fake,condition=condition,rule=rule)
                        for metric in ['roc_auc','balanced_accuracy','tpr','fpr','acc']:
                            values=[np.mean([r[metric] for r in part if r['seed']==seed]) for seed in [0,1,2]]
                            entry[metric]=float(np.mean(values));entry[metric+'_sd']=float(np.std(values,ddof=1))
                        overview.append(entry)
    a.write_csv(OUT/'archived_head_overview.csv',overview)
    (OUT/'final_analysis_protocol.json').write_text(json.dumps(dict(
        original_frozen_clip_final_features=True,archived_heads=True,new_training=False,
        full_test_counts=dict(real=2000,stargan=1000,vqgan=1000),
        data_roles='All operating thresholds use the known-source validation subset only. Test sources are compared under the same head.',
        original_threshold_rule='Original validation ACC-max threshold with archived epoch.',
        standardized_scores='(logit - median of pooled three-condition validation real logits) / pooled IQR.',
        geometry='L2-normalized CLIP embeddings; head gradient alignment uses raw training features.'),indent=2))


if __name__=='__main__':main()
