"""Recompute every reported metric from the exported per-image scores."""
from collections import defaultdict
import csv
import gzip
import itertools
import json
import math
import numpy as np
import torch
import run_ablation as run

KEY=['task','representation','normalization','seed','snapshot']


def key(row):
    return tuple(row[k] for k in KEY)


def verify_single19(rows,subset_mask,subset_rows):
    folder=run.OUT/'single19'
    while not (folder/'complete.json').exists():
        import time
        time.sleep(5)
    protocol=json.loads((folder/'protocol.json').read_text())
    assert protocol['parent_protocol_sha256']==run.PROTO_SHA
    digest=run.common.file_digest(folder/'protocol.json')
    cutrows=list(csv.DictReader((folder/'thresholds.csv').open()))
    assert len(cutrows)==72
    cuts={(*key(r),r['rule']):float(r['threshold']) for r in cutrows}
    count=0
    for task in run.PROTO['tasks']:
        for norm in run.NORMALIZATIONS:
            for seed in run.PROTO['seeds']:
                directory=folder/'runs'/task/'single19'/norm/f'seed{seed}'
                history=list(csv.DictReader((directory/'history.csv').open()))
                assert len(history)==100
                best=max(history,key=lambda r:(float(r['val_acc']),-float(r['val_fpr']),-int(r['epoch'])))
                for filename in ['head.pt','epoch100.pt']:
                    cp=torch.load(directory/filename,weights_only=True)
                    assert cp['protocol_sha256']==digest and cp['n_parameters']==262657
                    assert cp['selected_epoch']==(int(best['epoch']) if filename=='head.pt' else 100)
                    for split in ['train','val']:
                        inds=run.task_indices(rows[split],task,split)
                        assert cp[split+'_hashes']==[rows[split][int(i)]['sha256'] for i in inds]
                    assert all(torch.isfinite(v).all() for v in cp['state'].values())
                    count+=1
    assert count==24
    saved=list(csv.DictReader((folder/'metrics.csv').open()));assert len(saved)==1152
    metricmap={(*key(r),r['condition'],r['test_fake'],r['rule']):r for r in saved}
    ids=[r['sha256'] for r in rows['test']]
    y=np.array([int(r['Target']) for r in rows['test']]);sources=np.array([r['source'] for r in rows['test']])
    score_count=metric_count=0
    with gzip.open(folder/'test_scores.csv.gz','rt',newline='') as file:
        for k,part in itertools.groupby(csv.DictReader(file),key=lambda r:(*key(r),r['condition'])):
            part=list(part);assert [r['image_id'] for r in part]==ids
            assert np.array_equal([int(r['y_true']) for r in part],y)
            scores=np.array([float(r['score']) for r in part]);assert np.isfinite(scores).all()
            for target,source in [('stargan','STARGAN'),('vqgan','taming_transformer_VQGAN')]:
                select=(y==0)|(sources==source)
                for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                    computed=run.audit.get_metrics(y[select],scores[select],cuts[(*k[:-1],rule)])
                    savedrow=metricmap[(*k,target,rule)]
                    for metric,value in computed.items():assert abs(value-float(savedrow[metric]))<1e-12
                    info=dict(zip(KEY,k[:-1]));info['seed']=int(info['seed'])
                    smaller=select&subset_mask
                    subset_rows.append(dict(**info,condition=k[-1],test_fake=target,
                        relation='seen' if target==info['task'] else 'unseen',rule=rule,epoch=int(savedrow['epoch']),
                        **run.audit.get_metrics(y[smaller],scores[smaller],cuts[(*k[:-1],rule)])))
                    metric_count+=1
            score_count+=len(part)
    assert score_count==768000 and metric_count==1152
    result=dict(passed=True,training_runs=12,checkpoints=count,test_scores=score_count,recomputed_metrics=metric_count)
    run.common.atomic_json(folder/'verification.json',result)
    return result


def main():
    run.initialize()
    assert (run.OUT/'evaluation_complete.json').exists()
    assert json.loads((run.OUT/'training_complete.json').read_text())['protocol_sha256']==run.PROTO_SHA
    rows={s:run.common.read_rows(run.DATA,s) for s in ['train','val','test']};run.check_disjoint(rows)
    subset_protocol=json.loads((run.OUT/'pilot_exclusion_protocol.json').read_text())
    kept=set(subset_protocol['kept_ids'])
    subset_mask=np.array([r['sha256'] in kept for r in rows['test']])
    assert subset_mask.sum()==3452
    subset_rows=[]
    caches=[]
    for split,conditions in [('train',run.CONDITIONS),('val',run.CONDITIONS),('test',run.common.TEST_CONDITIONS)]:
        for condition in conditions:
            meta=run.common.feature_metadata(run.OUT,run.DATA,split,condition,True)
            values=run.common.load_features(run.OUT,run.DATA,split,condition,True)
            assert len(values)==len(rows[split])
            caches.append(dict(split=split,condition=condition,n=len(values),contract_sha256=run.common.json_digest(meta)))
            del values
    checkpoint_count=0
    for task in run.PROTO['tasks']:
        expected={s:run.task_indices(rows[s],task,s,run.PROTO['selection_seed']) for s in ['train','val']}
        for rep in run.REPRESENTATIONS:
            for norm in run.NORMALIZATIONS:
                for seed in run.PROTO['seeds']:
                    directory=run.run_directory(task,rep,norm,seed)
                    history=list(csv.DictReader((directory/'history.csv').open()))
                    assert len(history)==100
                    best=max(history,key=lambda r:(float(r['val_acc']),-float(r['val_fpr']),-int(r['epoch'])))
                    for filename in ['head.pt','epoch100.pt']:
                        cp=torch.load(directory/filename,weights_only=True)
                        assert cp['protocol_sha256']==run.PROTO_SHA
                        assert cp['selected_epoch']==(int(best['epoch']) if filename=='head.pt' else 100)
                        for split in ['train','val']:
                            assert cp[split+'_indices']==expected[split].tolist()
                            assert cp[split+'_hashes']==[rows[split][int(i)]['sha256'] for i in expected[split]]
                        assert all(torch.isfinite(t).all() for t in cp['state'].values())
                        assert cp['n_parameters']==(197121 if rep=='final_768' else 262657)
                        checkpoint_count+=1
    assert checkpoint_count==72
    cuts=list(csv.DictReader((run.OUT/'thresholds.csv').open()));assert len(cuts)==216
    cutmap={(*key(r),r['rule']):float(r['threshold']) for r in cuts}
    metric_rows=list(csv.DictReader((run.OUT/'metrics.csv').open()));assert len(metric_rows)==3456
    metricmap={(*key(r),r['condition'],r['test_fake'],r['rule']):r for r in metric_rows}
    validation_count=0;condition_counts=defaultdict(lambda:defaultdict(int))
    with gzip.open(run.OUT/'validation_scores.csv.gz','rt',newline='') as file:
        for r in csv.DictReader(file):
            validation_count+=1
            y=int(r['y_true']);score=float(r['score']);assert math.isfinite(score)
            if y:
                expected='STARGAN' if r['task']=='stargan' else 'taming_transformer_VQGAN'
                assert r['source']==expected
            else:assert r['source']=='imdb_wiki'
            k=(*key(r),r['condition']);condition_counts[k]['n_fake' if y else 'n_real']+=1
            if not y:
                for rule in ['validation_real_fpr_1pct','validation_real_fpr_5pct']:
                    condition_counts[k][rule]+=int(score>=cutmap[(*key(r),rule)])
    assert validation_count==324000 and len(condition_counts)==216
    for counts in condition_counts.values():
        assert counts['n_real']==1000 and counts['n_fake']==500
        assert counts['validation_real_fpr_1pct']<=10 and counts['validation_real_fpr_5pct']<=50
    expected_ids=[r['sha256'] for r in rows['test']]
    expected_y=np.array([int(r['Target']) for r in rows['test']])
    expected_sources=np.array([r['source'] for r in rows['test']])
    test_count=metric_count=0
    with gzip.open(run.OUT/'test_scores.csv.gz','rt',newline='') as file:
        reader=csv.DictReader(file)
        for k,part in itertools.groupby(reader,key=lambda r:(*key(r),r['condition'])):
            part=list(part);assert len(part)==4000
            assert [r['image_id'] for r in part]==expected_ids
            assert [r['source'] for r in part]==expected_sources.tolist()
            assert np.array_equal([int(r['y_true']) for r in part],expected_y)
            scores=np.array([float(r['score']) for r in part]);assert np.isfinite(scores).all()
            for target,source in [('stargan','STARGAN'),('vqgan','taming_transformer_VQGAN')]:
                select=(expected_y==0)|(expected_sources==source)
                for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                    computed=run.audit.get_metrics(expected_y[select],scores[select],cutmap[(*k[:-1],rule)])
                    saved=metricmap[(*k,target,rule)]
                    for metric,value in computed.items():assert abs(value-float(saved[metric]))<1e-12,(k,metric)
                    info=dict(zip(KEY,k[:-1]));info['seed']=int(info['seed'])
                    smaller=select&subset_mask
                    subset_rows.append(dict(**info,condition=k[-1],test_fake=target,
                        relation='seen' if target==info['task'] else 'unseen',rule=rule,epoch=int(saved['epoch']),
                        **run.audit.get_metrics(expected_y[smaller],scores[smaller],cutmap[(*k[:-1],rule)])))
                    assert int(saved['tp'])+int(saved['fn'])==1000
                    assert int(saved['tn'])+int(saved['fp'])==2000
                    metric_count+=1
            test_count+=len(part)
    assert test_count==2304000 and metric_count==3456
    source_paths=[run.OUT/'protocol.json',run.OUT/'run_ablation.py',
        run.OUT/'run_single19.py',run.OUT/'single19/protocol.json',
        run.LOCAL/'source/face_detection/extract_features.py',run.LOCAL/'source/face_detection/clip_layers.py',
        run.LOCAL/'source/face_detection/common.py',run.LOCAL/'source/face_detection/models.py']
    supplement=verify_single19(rows,subset_mask,subset_rows)
    assert len(subset_rows)==4608
    original_output=run.OUT
    subset_output=original_output/'pilot_excluded';subset_output.mkdir(exist_ok=True)
    run.audit.write_csv(subset_output/'metrics.csv',subset_rows)
    try:
        run.OUT=subset_output
        run.summarize(subset_rows)
    finally:run.OUT=original_output
    run.common.atomic_json(subset_output/'protocol.json',subset_protocol)
    result=dict(passed=True,training_runs=36,checkpoints=checkpoint_count,validation_scores=validation_count,
        test_scores=test_count,recomputed_metric_rows=metric_count,
        single19_supplement=supplement,total_training_runs=48,total_test_scores=test_count+supplement['test_scores'],
        total_full_metric_rows=4608,pilot_excluded_metric_rows=len(subset_rows),
        validation_real_budget_satisfied=True,caches=caches,
        source_sha256={str(p.relative_to(run.REVIEW)):run.common.file_digest(p) for p in source_paths},
        controls=json.loads((run.OUT/'controls_verification.json').read_text()))
    run.common.atomic_json(run.OUT/'verification.json',result)
    print(json.dumps({k:result[k] for k in ['passed','training_runs','checkpoints','validation_scores','test_scores','recomputed_metric_rows']},indent=2))


if __name__=='__main__':main()
