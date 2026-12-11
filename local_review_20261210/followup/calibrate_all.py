"""Full fixed-checkpoint decision-rule comparison, using validation only."""
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'audit_fusion'))
import diagnose as audit

RULES=['original','validation_balanced_accuracy','validation_f1','validation_gap_lower_edge',
       'validation_real_fpr_1pct','validation_real_fpr_5pct','default_logit_zero']


def optimize(y,s,metric):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=np.float64)
    values,inverse=np.unique(s,return_inverse=True)
    positive=np.bincount(inverse,weights=y,minlength=len(values))
    negative=np.bincount(inverse,weights=1-y,minlength=len(values))
    fn=np.r_[0,np.cumsum(positive)];tn=np.r_[0,np.cumsum(negative)]
    tp=y.sum()-fn;fp=(1-y).sum()-tn
    cuts=np.r_[np.nextafter(values[0],-np.inf),values[:-1]/2+values[1:]/2,np.nextafter(values[-1],np.inf)]
    cuts[1:-1]=np.where(cuts[1:-1]<=values[:-1],values[1:],cuts[1:-1])
    objective=(tp/y.sum()+tn/(1-y).sum())/2 if metric=='balanced_accuracy' else 2*tp/np.maximum(2*tp+fp+fn,1)
    fpr=fp/(1-y).sum()
    i=max(range(len(cuts)),key=lambda j:(objective[j],-fpr[j],cuts[j]))
    return float(cuts[i]),float(objective[i]),int(np.sum(objective==objective[i]))


def main():
    protocol=dict(peer_commit='fec6ab5cedd62e6018cbf7b8f09890d3a45378b0',
        rules=RULES,scope='4 heads x 3 tasks x 3 original validation-selected checkpoints x 8 test conditions',
        fixed_weights=True,fixed_epochs=True,retrained=False,
        selection='validation rules only; objective ties lower FPR then higher threshold; grouped-score midpoints',
        primary_comparison='original versus validation_real_fpr_1pct; other rules diagnostic',
        notes='Source-real empirical FPR budget, not test ROC TPR@fixed FPR. Historical test already inspected.')
    (OUT/'calibration_protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(4)
    common=audit.common;common.configure_weights(audit.ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    manifest={s:common.read_rows(audit.DATA,s) for s in ['train','val','test']}
    validation=defaultdict(list)
    with zipfile.ZipFile(audit.PEER/'checkpoint_review_20261207/dda4220-checkpoint-review.zip') as z:
        with gzip.GzipFile(fileobj=io.BytesIO(z.read('validation_scores.csv.gz'))) as f:
            for r in csv.DictReader(io.TextIOWrapper(f)):
                validation[(r['task'],r['head'],int(r['seed']))].append(r)
    feature={c:common.load_features(audit.CACHE,audit.DATA,'val',c) for c in common.MODEL_SELECT_CONDITIONS}
    metrics=[];val_metrics=[];all_scores=[];thresholds=[];distribution=[]
    def run(task,head,seed,config,predictions):
        val=validation[task,head,seed]
        y=np.array([int(r['y_true']) for r in val]);s=np.array([float(r['logit_fake']) for r in val])
        original=float(config['threshold_logit']);cuts=audit.thresholds(val,original)
        opt={}
        for name in ['balanced_accuracy','f1']:
            cut,value,n=optimize(y,s,name);cuts['validation_'+name]=cut;opt[name]=(value,n)
        cuts['default_logit_zero']=0.0
        real=s[y==0];fake=s[y==1]
        for rule in RULES:
            cut=cuts[rule];vm=audit.get_metrics(y,s,cut)
            val_metrics.append(dict(task=task,head=head,seed=seed,rule=rule,**vm))
            thresholds.append(dict(task=task,head=head,seed=seed,rule=rule,threshold=cut,best_epoch=config['best_epoch'],
                validation_real_max=float(real.max()),validation_fake_min=float(fake.min()),
                identical_validation_predictions_to_original=bool(np.array_equal(s>=cut,s>=original)),
                validation_acc=vm['acc'],validation_tpr=vm['tpr'],validation_fpr=vm['fpr'],
                validation_balanced_accuracy=vm['balanced_accuracy'],validation_f1=vm['f1']))
        groups=defaultdict(list)
        for r in predictions:groups[r['condition']].append(r)
        assert set(groups)==set(common.TEST_CONDITIONS)
        for condition,part in groups.items():
            yy=np.array([int(r['y_true']) for r in part]);ss=np.array([float(r['logit_fake']) for r in part])
            for rule in RULES:
                metrics.append(dict(task=task,head=head,seed=seed,condition=condition,rule=rule,
                                    threshold=cuts[rule],**audit.get_metrics(yy,ss,cuts[rule])))
            for target in [0,1]:
                for split,ps,py in [('test',ss,yy),('validation',s,y)]:
                    if split=='validation':
                        mask=np.array([r['condition']==condition for r in val])
                        if not mask.any():continue
                        z=ps[mask & (py==target)]
                    else:z=ps[py==target]
                    q=np.quantile(z,[.01,.05,.25,.5,.75,.95,.99])
                    distribution.append(dict(task=task,head=head,seed=seed,split=split,condition=condition,target=target,n=len(z),
                        **{k:float(v) for k,v in zip(['p01','p05','p25','median','p75','p95','p99'],q)}))
        for r in val:
            all_scores.append(dict(task=task,head=head,seed=seed,condition=r['condition'],image_id=r['image_id'],
                                   y_true=r['y_true'],logit_fake=r['logit_fake']))
        print('Calibrated',task,head,seed,flush=True)
    for task in ['both','stargan','vqgan']:
        indices=audit.task_indices(manifest['val'],task,'val')
        for head in ['linear','mlp']:
            for seed in [0,1,2]:
                directory=audit.BASE/'runs'/task/head/'mixed3'/f'seed{seed}'
                cp=torch.load(directory/'head.pt',map_location='cpu',weights_only=True)
                model=audit.build_head(head);model.load_state_dict(cp['state']);model.eval()
                val=[]
                for condition in common.MODEL_SELECT_CONDITIONS:
                    with torch.inference_mode():score=model(torch.from_numpy(feature[condition][indices])).squeeze(1).numpy()
                    for i,value in zip(indices,score):
                        r=manifest['val'][int(i)]
                        val.append(dict(condition=condition,image_id=r['sha256'],y_true=r['Target'],logit_fake=float(value)))
                validation[task,head,seed]=val
                with (directory/'evaluation/predictions.csv').open() as f:pred=audit.read_csv(f)
                run(task,head,seed,cp,pred)
    for group,task,head,_ in audit.GROUPS:
        with zipfile.ZipFile(audit.PEER/f'group-{group:02d}-{task}-{head}.zip') as z:
            for seed in [0,1,2]:
                prefix=f'runs/{task}/{head}/mixed3/seed{seed}/'
                cp=json.loads(z.read(prefix+'config.json'))
                run(task,head,seed,cp,audit.zip_csv(z,prefix+'evaluation/predictions.csv'))
    assert len(metrics)==2016 and len(thresholds)==252 and len(all_scores)==180000
    for name,rows in [('calibration_metrics.csv',metrics),('calibration_thresholds.csv',thresholds),
                      ('calibration_validation_metrics.csv',val_metrics),('full_score_distributions.csv',distribution)]:
        audit.write_csv(OUT/name,rows)
    with gzip.open(OUT/'all_validation_scores.csv.gz','wt',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(all_scores[0]));w.writeheader();w.writerows(all_scores)
    overview=[]
    for task in ['both','stargan','vqgan']:
        for head in ['linear','mlp','multi_mlp','rine']:
            for rule in RULES:
                selected=[r for r in metrics if (r['task'],r['head'],r['rule'])==(task,head,rule)]
                entry=dict(task=task,head=head,rule=rule,n_seeds=3)
                for m in ['acc','ap','roc_auc','tpr','fpr','balanced_accuracy','f1']:
                    v=[np.mean([r[m] for r in selected if r['seed']==seed]) for seed in [0,1,2]]
                    entry[m+'_mean']=float(np.mean(v));entry[m+'_std']=float(np.std(v,ddof=1))
                cond={c:np.mean([r['fpr'] for r in selected if r['condition']==c]) for c in common.TEST_CONDITIONS}
                entry['worst_condition_fpr_mean']=float(max(cond.values()));entry['worst_fpr_condition']=max(cond,key=cond.get)
                overview.append(entry)
    audit.write_csv(OUT/'calibration_overview.csv',overview)
    # Verify the four earlier rules reproduce already audited results exactly.
    original=audit.read_csv((audit.OUT/'diagnostic_metrics.csv').open())
    index={(r['task'],r['head'],r['seed'],r['condition'],r['rule']):r for r in original}
    n=0
    for r in metrics:
        key=tuple(str(r[k]) for k in ['task','head','seed','condition','rule'])
        if key in index:
            for m in ['acc','ap','roc_auc','tpr','fpr','balanced_accuracy','f1']:
                assert abs(r[m]-float(index[key][m]))<1e-12
            n+=1
    assert n==1152
    (OUT/'calibration_audit.json').write_text(json.dumps(dict(passed=True,runs=36,rules=7,metrics_rows=len(metrics),
        original_metric_rows_reproduced=n,validation_score_rows=len(all_scores),test_used_to_choose_cutoff=False),indent=2))
    print('Full calibration comparison complete',flush=True)


if __name__=='__main__':main()
