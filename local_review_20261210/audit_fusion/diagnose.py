"""Independent audit and validation-only operating point diagnostic; no target fitting."""
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, confusion_matrix
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from face_detection import common
from face_detection.models import build_head
from face_detection.tasks import task_indices, test_indices, check_disjoint

DATA = ROOT.parent / 'midterm/01期中数据集'
CACHE = ROOT.parent / 'midterm/results'
PEER = ROOT / 'results/multilayer_six_20261203'
BASE = ROOT / 'results/basic_linear_mlp/final_six_20261202'
GROUPS = [(3,'both','multi_mlp','all'), (4,'both','rine','all'),
          (7,'stargan','multi_mlp','vqgan'), (8,'stargan','rine','vqgan'),
          (11,'vqgan','multi_mlp','stargan'), (12,'vqgan','rine','stargan')]
CONDITIONS = list(common.TEST_CONDITIONS)


def read_csv(file):
    return list(csv.DictReader(file))


def zip_csv(z, name):
    with z.open(name) as file:
        return read_csv(io.TextIOWrapper(file, encoding='utf8', newline=''))


def file_hash(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf8', newline='') as file:
        writer = csv.DictWriter(file, list(rows[0])); writer.writeheader(); writer.writerows(rows)


def get_metrics(y, score, threshold):
    tn,fp,fn,tp = confusion_matrix(y, score >= threshold, labels=[0,1]).ravel()
    return dict(acc=(tp+tn)/len(y), ap=average_precision_score(y,score),
                roc_auc=roc_auc_score(y,score), tpr=tp/(tp+fn), fpr=fp/(fp+tn),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                f1=2*tp/(2*tp+fp+fn), tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn))


def thresholds(val, original):
    # Fixed before inspecting diagnostic test results: alpha=1% and 5%,
    # shared across every model; control each of the three known conditions.
    y=np.array([int(r['y_true']) for r in val]);s=np.array([float(r['logit_fake']) for r in val])
    negative=s[s<original]
    edge=np.nextafter(negative.max(), np.inf) if len(negative) else np.nextafter(s.min(),-np.inf)
    result={'original':original,'validation_gap_lower_edge':edge}
    for alpha in [0.01,0.05]:
        per_condition=[]
        for c in common.MODEL_SELECT_CONDITIONS:
            real=np.sort([float(r['logit_fake']) for r in val if r['condition']==c and int(r['y_true'])==0])
            allowed=int(np.floor(len(real)*alpha))
            # score >= threshold; strict nextafter prevents ties from increasing FPR.
            per_condition.append(np.nextafter(real[len(real)-allowed-1],np.inf))
        cutoff=float(max(per_condition))
        for c in common.MODEL_SELECT_CONDITIONS:
            real=np.array([float(r['logit_fake']) for r in val if r['condition']==c and int(r['y_true'])==0])
            assert np.mean(real >= cutoff) <= alpha
        result[f'validation_real_fpr_{int(alpha*100)}pct']=cutoff
    assert np.array_equal(s>=original,s>=edge)
    return result


def main():
    torch.set_num_threads(4)
    rows={s:common.read_rows(DATA,s) for s in ['train','val','test']}
    check_disjoint(rows)
    common.configure_weights(ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    # Commit rules before reading any prediction scores in this audit.
    protocol=dict(peer_commit='fec6ab5cedd62e6018cbf7b8f09890d3a45378b0',
        scope='original validation-selected checkpoints; 18 peer + 18 baseline runs',
        selection_seed=20261201,conditions=CONDITIONS,
        rules=['original','validation_gap_lower_edge','validation_real_fpr_1pct','validation_real_fpr_5pct'],
        primary_diagnostic='validation_real_fpr_1pct',
        real_fpr_rule='maximum per-condition validation-real cutoff; at most alpha FPR per known validation condition',
        changed_weights=False,fit_on_test=False,
        limitation='historical test has been explored; diagnostics are not a new blind confirmation')
    (OUT/'diagnostic_protocol.json').write_text(json.dumps(protocol,indent=2))
    peer_val=defaultdict(list)
    with zipfile.ZipFile(PEER/'checkpoint_review_20261207/dda4220-checkpoint-review.zip') as z:
        with gzip.GzipFile(fileobj=io.BytesIO(z.read('validation_scores.csv.gz'))) as f:
            for r in csv.DictReader(io.TextIOWrapper(f)):
                peer_val[(r['task'],r['head'],int(r['seed']))].append(r)
    assert sum(map(len,peer_val.values()))==90000
    original_tests=rows['test']; original_testmap={r['sha256']:r for r in original_tests}
    validation_feature={c:common.load_features(CACHE,DATA,'val',c) for c in common.MODEL_SELECT_CONDITIONS}
    diagnostics=[]; details=[]; audit_records=[]; distributions=[]

    def audit_run(task,head,seed,config,history,predictions,saved_metrics,val):
        key=(task,head,seed)
        for split in ['train','val']:
            inds=task_indices(rows[split],task,split,20261201)
            assert config[split+'_indices']==inds.tolist(),key
            assert config[split+'_hashes']==[rows[split][int(i)]['sha256'] for i in inds],key
        assert config['backbone_sha256']==common.backbone_digest()
        assert len(history)==100 and [int(r['epoch']) for r in history]==list(range(1,101))
        best=max(history,key=lambda r:(float(r['val_acc']),-float(r['val_fpr']),-int(r['epoch'])))
        assert int(best['epoch'])==config['best_epoch']
        threshold=float(config['threshold_logit'])
        expected_val={rows['val'][int(i)]['sha256'] for i in task_indices(rows['val'],task,'val')}
        assert len(val)==3*len(expected_val)
        for c in common.MODEL_SELECT_CONDITIONS:
            part=[r for r in val if r['condition']==c]
            assert {r['image_id'] for r in part}==expected_val
            assert len(part)==len(expected_val)
        val_map={r['sha256']:r for r in rows['val']}
        for r in val:
            assert int(r['y_true'])==int(val_map[r['image_id']]['Target'])
        vy=np.array([int(r['y_true']) for r in val]);vs=np.array([float(r['logit_fake']) for r in val])
        val_accuracy=accuracy_score(vy,vs>=threshold)
        assert abs(val_accuracy-float(config['validation_acc']))<1e-12
        rules=thresholds(val,threshold)
        by_condition=defaultdict(list)
        for r in predictions:by_condition[r['condition']].append(r)
        metricmap={r['condition']:r for r in saved_metrics}
        assert set(by_condition)==set(CONDITIONS)
        ids=[original_tests[int(i)]['sha256'] for i in test_indices(original_tests, 'all' if task=='both' else ('vqgan' if task=='stargan' else 'stargan'))]
        training_validation_hashes=set(config['train_hashes'])|set(config['val_hashes'])
        for c,part in by_condition.items():
            assert [r['image_id'] for r in part]==ids
            for r in part:
                match=original_testmap[r['image_id']]
                assert int(r['y_true'])==int(match['Target']) and r['source']==match['source']
                assert r['image_id'] not in training_validation_hashes
            y=np.array([int(r['y_true']) for r in part]);score=np.array([float(r['logit_fake']) for r in part])
            assert np.array_equal(score>=threshold,np.array([int(r['y_pred']) for r in part]))
            m=get_metrics(y,score,threshold)
            for k in m:
                if k in metricmap[c]: assert abs(m[k]-float(metricmap[c][k]))<1e-12,(key,c,k)
            for rule,cutoff in rules.items():
                diagnostics.append(dict(task=task,head=head,seed=seed,condition=c,rule=rule,
                                        threshold=float(cutoff),**get_metrics(y,score,cutoff)))
            for target in [0,1]:
                z=score[y==target]; q=np.quantile(z,[0,.01,.05,.5,.95,.99,1])
                distributions.append(dict(task=task,head=head,seed=seed,split='test',condition=c,target=target,
                    **{k:float(v) for k,v in zip(['min','q01','q05','median','q95','q99','max'],q)}))
        for rule,cutoff in rules.items():
            vm=get_metrics(vy,vs,cutoff)
            details.append(dict(task=task,head=head,seed=seed,rule=rule,threshold=float(cutoff),
                validation_acc=vm['acc'],validation_fpr=vm['fpr'],validation_tpr=vm['tpr'],
                validation_real_max=float(vs[vy==0].max()),validation_fake_min=float(vs[vy==1].min()),
                validation_gap=float(vs[vy==1].min()-vs[vy==0].max()),best_epoch=config['best_epoch']))
        audit_records.append(dict(task=task,head=head,seed=seed,n_validation=len(val),n_prediction=len(predictions),passed=True))
        print('Verified and diagnosed',task,head,seed,flush=True)

    for group,task,head,target in GROUPS:
        z=zipfile.ZipFile(PEER/f'group-{group:02d}-{task}-{head}.zip')
        for seed in [0,1,2]:
            prefix=f'runs/{task}/{head}/mixed3/seed{seed}/'
            config=json.loads(z.read(prefix+'config.json'))
            checkpoint=torch.load(io.BytesIO(z.read(prefix+'head.pt')),weights_only=True,map_location='cpu')
            assert {k:v for k,v in checkpoint.items() if k!='state'}==config
            audit_run(task,head,seed,config,zip_csv(z,prefix+'history.csv'),
                zip_csv(z,prefix+'evaluation/predictions.csv'),zip_csv(z,prefix+'evaluation/metrics_per_seed.csv'),
                peer_val[(task,head,seed)])
    for task in ['both','stargan','vqgan']:
        for head in ['linear','mlp']:
            inds=task_indices(rows['val'],task,'val')
            for seed in [0,1,2]:
                directory=BASE/'runs'/task/head/'mixed3'/f'seed{seed}'
                config=json.loads((directory/'config.json').read_text())
                cp=torch.load(directory/'head.pt',weights_only=True,map_location='cpu')
                model=build_head(head);model.load_state_dict(cp['state']);model.eval()
                val=[]
                for c in common.MODEL_SELECT_CONDITIONS:
                    with torch.no_grad(): scores=model(torch.from_numpy(validation_feature[c][inds])).squeeze(1).numpy()
                    for i,s in zip(inds,scores):
                        r=rows['val'][int(i)]
                        val.append(dict(condition=c,image_id=r['sha256'],y_true=r['Target'],logit_fake=float(s)))
                with (directory/'history.csv').open() as f:history=read_csv(f)
                with (directory/'evaluation/predictions.csv').open() as f:predictions=read_csv(f)
                with (directory/'evaluation/metrics_per_seed.csv').open() as f:saved=read_csv(f)
                audit_run(task,head,seed,config,history,predictions,saved,val)
    assert len(audit_records)==36 and len(diagnostics)==1152
    write_csv(OUT/'diagnostic_metrics.csv',diagnostics)
    write_csv(OUT/'validation_thresholds.csv',details)
    write_csv(OUT/'score_distributions.csv',distributions)
    aggregate=[]
    for task in ['both','stargan','vqgan']:
        for head in ['linear','mlp','multi_mlp','rine']:
            for rule in protocol['rules']:
                selected=[r for r in diagnostics if (r['task'],r['head'],r['rule'])==(task,head,rule)]
                entry=dict(task=task,head=head,rule=rule,n_seeds=3)
                for metric in ['acc','ap','roc_auc','tpr','fpr','balanced_accuracy','f1']:
                    per_seed=[np.mean([r[metric] for r in selected if r['seed']==s]) for s in [0,1,2]]
                    entry[metric+'_mean']=float(np.mean(per_seed));entry[metric+'_std']=float(np.std(per_seed,ddof=1))
                aggregate.append(entry)
    write_csv(OUT/'diagnostic_overview.csv',aggregate)
    (OUT/'audit.json').write_text(json.dumps(dict(passed=True,runs=audit_records,
        total_predictions=sum(r['n_prediction'] for r in audit_records),
        primary_diagnostic=protocol['primary_diagnostic'],test_labels_used_for_threshold=False),indent=2))
    print('PASS: 36 runs, 960000 archived predictions audited; validation-only diagnostics complete.',flush=True)


if __name__=='__main__':main()
