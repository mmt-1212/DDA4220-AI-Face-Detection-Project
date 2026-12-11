"""Exploratory single-layer control, kept separate from the frozen 36-run protocol."""
from collections import defaultdict
import csv
import gzip
import json
import time
import numpy as np
import torch
import run_ablation as run

FULL=run.OUT
DEST=FULL/'single19';DEST.mkdir(exist_ok=True)


def features(split,condition):
    marker=run.common.feats_dir(FULL,True)/f'{split}__{condition}.ids.json'
    while not marker.exists():time.sleep(5)
    meta=run.common.feature_metadata(FULL,run.DATA,split,condition,True)
    contract=run.common.json_digest(meta)
    result=[]
    for index,begin in enumerate(range(0,len(meta['sha256']),512)):
        path=run.common.shard_path(run.common.feats_dir(FULL,True),split,condition,index)
        shard=run.common.validate_shard(path,min(512,len(meta['sha256'])-begin),contract,True)
        result.append(shard[:,18,:].astype(np.float32))
    return {'single19':np.concatenate(result)}


def main():
    run.initialize()
    protocol={**run.PROTO,'representations':{'single19':'Block19 ln_2 CLS, 1024 dimensions, no layer averaging.'},
        'n_training_runs':12,'parent_protocol_sha256':run.PROTO_SHA,
        'purpose':'Check whether averaging the 12-22 window masks the signal in the original pilot layer19.',
        'limitations':'Added after inspecting the main ablation original-condition results. Explicit exploratory supplement, not a replacement for the frozen 36-run comparison.'}
    run.common.atomic_json(DEST/'protocol.json',protocol)
    run.OUT=DEST;run.PROTO=protocol;run.PROTO_SHA=run.common.file_digest(DEST/'protocol.json')
    rows={s:run.common.read_rows(run.DATA,s) for s in ['train','val','test']};run.check_disjoint(rows)
    values={s:{c:features(s,c) for c in run.CONDITIONS} for s in ['train','val']}
    for task in protocol['tasks']:
        for norm in run.NORMALIZATIONS:
            for seed in protocol['seeds']:run.fit(task,'single19',norm,seed,values,rows)
    models=[];thresholds=[]
    for task in protocol['tasks']:
        vi=run.task_indices(rows['val'],task,'val')
        for norm in run.NORMALIZATIONS:
            for seed in protocol['seeds']:
                for filename,snapshot in [('head.pt','val_selected'),('epoch100.pt','epoch100')]:
                    cp=torch.load(run.run_directory(task,'single19',norm,seed)/filename,weights_only=True)
                    model=run.build_head('mlp',1024,256);model.load_state_dict(cp['state']);model.eval()
                    records=[]
                    for c in run.CONDITIONS:
                        scores=run.score(model,torch.from_numpy(run.transform(values['val'][c]['single19'][vi],norm)))
                        records += [dict(condition=c,y_true=int(rows['val'][int(i)]['Target']),logit_fake=float(s)) for i,s in zip(vi,scores)]
                    cuts=run.audit.thresholds(records,cp['threshold'])
                    info=dict(task=task,representation='single19',normalization=norm,seed=seed,snapshot=snapshot,epoch=cp['selected_epoch'])
                    models.append((info,model,cuts))
                    thresholds += [dict(**info,rule=rule,threshold=cuts[rule]) for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']]
    run.audit.write_csv(DEST/'thresholds.csv',thresholds)
    y=np.array([int(r['Target']) for r in rows['test']]);sources=np.array([r['source'] for r in rows['test']])
    metrics=[]
    with gzip.open(DEST/'test_scores.csv.gz','wt',newline='') as file:
        fields=['task','representation','normalization','seed','snapshot','epoch','condition','image_id','y_true','score']
        writer=csv.DictWriter(file,fields);writer.writeheader()
        for c in run.common.TEST_CONDITIONS:
            data=features('test',c)['single19']
            for info,model,cuts in models:
                scores=run.score(model,torch.from_numpy(run.transform(data,info['normalization'])))
                writer.writerows(dict(**info,condition=c,image_id=r['sha256'],y_true=int(r['Target']),score=float(s)) for r,s in zip(rows['test'],scores))
                for target,source in [('stargan','STARGAN'),('vqgan','taming_transformer_VQGAN')]:
                    select=(y==0)|(sources==source)
                    for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                        metrics.append(dict(**info,condition=c,test_fake=target,relation='seen' if target==info['task'] else 'unseen',rule=rule,
                            **run.audit.get_metrics(y[select],scores[select],cuts[rule])))
            run.audit.write_csv(DEST/'metrics.csv',metrics)
            print('SINGLE19 EVAL',c,flush=True)
    grouped=defaultdict(list)
    keys=['task','representation','normalization','snapshot','test_fake','relation','rule']
    for r in metrics:grouped[tuple(r[k] for k in keys)].append(r)
    summary=[]
    for k,part in grouped.items():
        for scope,conditions in [('original',['original']),('eight_condition_mean',run.common.TEST_CONDITIONS),('common_unseen_processing',run.common.UNSEEN_COMMON)]:
            entry=dict(zip(keys,k),condition_scope=scope)
            for metric in ['acc','balanced_accuracy','roc_auc','ap','f1','tpr','fpr']:
                perseed=[np.mean([r[metric] for r in part if r['seed']==seed and r['condition'] in conditions]) for seed in protocol['seeds']]
                entry[metric+'_mean']=float(np.mean(perseed));entry[metric+'_sd']=float(np.std(perseed,ddof=1))
            summary.append(entry)
    run.audit.write_csv(DEST/'overview.csv',summary)
    run.common.atomic_json(DEST/'complete.json',dict(passed=True,training_runs=12,checkpoints=24,metric_rows=len(metrics),protocol_sha256=run.PROTO_SHA))


if __name__=='__main__':main()
