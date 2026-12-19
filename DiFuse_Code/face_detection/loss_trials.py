"""Compare training losses on frozen CLIP features."""
from collections import defaultdict
import csv
import gzip
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from sklearn.metrics import confusion_matrix, average_precision_score, roc_auc_score
from . import common
from .train import epoch_matrix
from .tasks import task_indices, test_indices, check_disjoint
from .metrics import write_csv

OUT = common.WORKSPACE / 'outputs/loss_trials'


def get_metrics(y, score, threshold):
    tn,fp,fn,tp = confusion_matrix(y, score >= threshold, labels=[0,1]).ravel()
    return dict(acc=(tp+tn)/len(y), ap=average_precision_score(y,score),
                roc_auc=roc_auc_score(y,score), tpr=tp/(tp+fn), fpr=fp/(fp+tn),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                f1=2*tp/(2*tp+fp+fn), tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn))


def thresholds(val, original):
    # Each validation view must meet the same false positive limit.
    y=np.array([int(r['y_true']) for r in val]);s=np.array([float(r['logit_fake']) for r in val])
    negative=s[s<original]
    edge=np.nextafter(negative.max(), np.inf) if len(negative) else np.nextafter(s.min(),-np.inf)
    result={'original':original,'validation_gap_lower_edge':edge}
    for alpha in [0.01,0.05]:
        per_condition=[]
        for c in common.MODEL_SELECT_CONDITIONS:
            real=np.sort([float(r['logit_fake']) for r in val if r['condition']==c and int(r['y_true'])==0])
            allowed=int(np.floor(len(real)*alpha))
            # Exclude ties at the cutoff to stay within the false positive limit.
            per_condition.append(np.nextafter(real[len(real)-allowed-1],np.inf))
        cutoff=float(max(per_condition))
        for c in common.MODEL_SELECT_CONDITIONS:
            real=np.array([float(r['logit_fake']) for r in val if r['condition']==c and int(r['y_true'])==0])
            assert np.mean(real >= cutoff) <= alpha
        result[f'validation_real_fpr_{int(alpha*100)}pct']=cutoff
    assert np.array_equal(s>=original,s>=edge)
    return result


CONDITIONS = common.MODEL_SELECT_CONDITIONS
SPECS = {
    'bce': {},
    'label_smoothing': {'smoothing': 0.1},
    'consistency_1': {'three_view': True, 'consistency': 1.0},
    'consistency_5': {'three_view': True, 'consistency': 5.0},
    'feature_mixup': {'mixup_alpha': 0.2},
}


def make_model(spec):
    layers = [nn.Linear(768, 256), nn.ReLU()]
    if spec.get('dropout'):
        layers.append(nn.Dropout(spec['dropout']))
    layers.append(nn.Linear(256, 1))
    return nn.Sequential(*layers)


def js_loss(logits):
    log_probs = torch.stack([F.logsigmoid(-logits), F.logsigmoid(logits)], dim=-1)
    probabilities = log_probs.exp()
    average = probabilities.mean(dim=0).clamp_min(1e-12)
    return (probabilities * (log_probs - average.log())).sum(dim=-1).mean()


def scores(model, features):
    with torch.inference_mode():
        return model(features).squeeze(-1).numpy().astype(np.float64)


def fit(task, variant, seed, spec, features, labels, records, provenance):
    directory = OUT / 'runs' / task / variant / f'seed{seed}'
    if (directory / 'head.pt').exists() and (directory / 'epoch100.pt').exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.manual_seed(seed)
    model = make_model(spec)
    if spec.get('last_layer'):
        parent = torch.load(OUT/'runs'/task/'bce'/f'seed{seed}'/'head.pt', weights_only=True)
        model.load_state_dict(parent['state'])
        for parameter in model[0].parameters():
            parameter.requires_grad_(False)
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=0.001, weight_decay=spec.get('weight_decay', 0.0001))
    shuffle = torch.Generator().manual_seed(seed)
    augmentation_rng = torch.Generator().manual_seed(seed + 10000)
    mixup_rng = np.random.default_rng(seed + 20000)
    train_y = torch.from_numpy(labels['train']).float()
    val_y = np.tile(labels['val'], 3)
    val_x = torch.cat([features['val'][c] for c in CONDITIONS])
    history = []
    best_key = None
    best_state = None
    for epoch in range(1, 101):
        model.train()
        train_x = epoch_matrix(features['train'], 'mixed3', augmentation_rng)
        order = torch.randperm(len(train_x), generator=shuffle)
        total_classification = total_consistency = 0.0
        for start in range(0, len(train_x), 256):
            batch = order[start:start+256]
            target = train_y[batch]
            target = target*(1-spec.get('smoothing', 0)) + spec.get('smoothing', 0)/2
            if spec.get('three_view'):
                output = model(torch.cat([features['train'][c][batch] for c in CONDITIONS]))
                output = output.reshape(3, len(batch))
                classification = F.binary_cross_entropy_with_logits(output, target.expand_as(output))
                consistency = js_loss(output) if spec.get('consistency') else output.new_zeros(())
            else:
                xb = train_x[batch]
                if spec.get('mixup_alpha'):
                    weight = float(mixup_rng.beta(spec['mixup_alpha'], spec['mixup_alpha']))
                    permutation = torch.tensor(mixup_rng.permutation(len(batch)))
                    xb = weight*xb + (1-weight)*xb[permutation]
                    target = weight*target + (1-weight)*target[permutation]
                output = model(xb).squeeze(-1)
                classification = F.binary_cross_entropy_with_logits(output, target)
                consistency = output.new_zeros(())
            loss = classification + spec.get('consistency', 0)*consistency
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if spec.get('positive'):
                with torch.no_grad():
                    model[-1].weight.clamp_(min=0)
            total_classification += float(classification.detach())*len(batch)
            total_consistency += float(consistency.detach())*len(batch)
        model.eval()
        val_score = scores(model, val_x)
        cutoff, acc, tpr, fpr = common.best_threshold(val_y, val_score)
        with torch.no_grad():
            val_bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(val_score), torch.from_numpy(val_y).double()))
        history.append(dict(epoch=epoch,train_classification=total_classification/len(train_x),
            train_js=total_consistency/len(train_x),val_acc=acc,val_fpr=fpr,val_tpr=tpr,
            val_bce=val_bce,threshold=cutoff))
        key = (acc, -fpr, -epoch)
        if best_key is None or key > best_key:
            best_key = key
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            best_epoch, best_cutoff = epoch, cutoff
    metadata = dict(task=task,variant=variant,seed=seed,spec=spec,epochs=100,
        backbone_sha256=common.backbone_digest(),train_hashes=records['train'],val_hashes=records['val'],
        provenance=provenance,selection='pooled validation ACC; ties lower FPR then earlier epoch',
        lr=0.001,batch_size=256,weight_decay=spec.get('weight_decay',0.0001),
        three_view=spec.get('three_view',False),train_seconds=time.monotonic()-started)
    checkpoints = [('head.pt',best_state,best_epoch,best_cutoff),
        ('epoch100.pt',{k:v.detach().clone() for k,v in model.state_dict().items()},100,cutoff)]
    for filename,state,selected_epoch,threshold in checkpoints:
        cp = dict(metadata,state=state,selected_epoch=selected_epoch,threshold=threshold)
        temp = directory / (filename+'.tmp')
        torch.save(cp,temp)
        temp.replace(directory/filename)
    write_csv(directory/'history.csv',history)
    (directory/'config.json').write_text(json.dumps(dict(metadata,selected_epoch=best_epoch,threshold=best_cutoff),indent=2))
    print('TRAIN',task,variant,seed,'best',best_epoch,'seconds',round(metadata['train_seconds'],1),flush=True)


def evaluate(validation_features, test_features, rows, terminal_only=False):
    destination = OUT / 'terminal' if terminal_only else OUT
    destination.mkdir(exist_ok=True)
    result = []
    rule_records = []
    selected_scores = []
    for task in ['stargan','vqgan']:
        vi = task_indices(rows['val'],task,'val')
        target = 'vqgan' if task=='stargan' else 'stargan'
        ti = test_indices(rows['test'],target)
        test_y = np.array([int(rows['test'][int(i)]['Target']) for i in ti])
        candidates = [(v,v,'head.pt') for v in SPECS] + [('bce_epoch100','bce','epoch100.pt')]
        if terminal_only:
            candidates = [(v+'_epoch100',v,'epoch100.pt') for v in SPECS]
        for variant,model_variant,filename in candidates:
            for seed in [0,1,2]:
                cp = torch.load(OUT/'runs'/task/model_variant/f'seed{seed}'/filename, weights_only=True)
                model = make_model(cp['spec'])
                model.load_state_dict(cp['state'])
                model.eval()
                val = []
                for condition in CONDITIONS:
                    score = scores(model,validation_features[condition][vi])
                    for i,value in zip(vi,score):
                        r=rows['val'][int(i)]
                        val.append(dict(condition=condition,image_id=r['sha256'],y_true=r['Target'],logit_fake=float(value)))
                cuts = thresholds(val,cp['threshold'])
                for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                    rule_records.append(dict(task=task,variant=variant,seed=seed,rule=rule,threshold=cuts[rule],epoch=cp['selected_epoch']))
                for condition in common.TEST_CONDITIONS:
                    score = scores(model,test_features[condition][ti])
                    for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                        result.append(dict(task=task,variant=variant,seed=seed,condition=condition,
                            rule=rule,epoch=cp['selected_epoch'],**get_metrics(test_y,score,cuts[rule])))
                    for i,value in zip(ti,score):
                        r=rows['test'][int(i)]
                        selected_scores.append(dict(task=task,variant=variant,seed=seed,condition=condition,
                            image_id=r['sha256'],y_true=r['Target'],logit_fake=float(value)))
                print('EVAL',task,variant,seed,flush=True)
    write_csv(destination/'metrics.csv',result)
    write_csv(destination/'thresholds.csv',rule_records)
    with gzip.open(destination/'test_scores.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,list(selected_scores[0]));w.writeheader();w.writerows(selected_scores)
    overview = []
    paired = []
    for task in ['stargan','vqgan']:
        variants = [v+'_epoch100' for v in SPECS] if terminal_only else [*SPECS,'bce_epoch100']
        reference = 'bce_epoch100' if terminal_only else 'bce'
        for variant in variants:
            for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                part=[r for r in result if (r['task'],r['variant'],r['rule'])==(task,variant,rule)]
                entry=dict(task=task,variant=variant,rule=rule)
                for metric in ['acc','balanced_accuracy','roc_auc','ap','tpr','fpr','f1']:
                    values=[np.mean([r[metric] for r in part if r['seed']==seed]) for seed in [0,1,2]]
                    entry[metric+'_mean']=float(np.mean(values))
                    entry[metric+'_std']=float(np.std(values,ddof=1))
                    base=[np.mean([r[metric] for r in result if (r['task'],r['variant'],r['rule'],r['seed'])==(task,reference,rule,seed)]) for seed in [0,1,2]]
                    delta=np.array(values)-np.array(base)
                    paired.append(dict(task=task,variant=variant,rule=rule,metric=metric,
                        seed0=float(delta[0]),seed1=float(delta[1]),seed2=float(delta[2]),mean=float(delta.mean()),std=float(delta.std(ddof=1))))
                worst={c:np.mean([r['fpr'] for r in part if r['condition']==c]) for c in common.TEST_CONDITIONS}
                entry['worst_fpr_condition']=max(worst,key=worst.get)
                entry['worst_fpr']=float(max(worst.values()))
                overview.append(entry)
    write_csv(destination/'overview.csv',overview)
    write_csv(destination/'paired_deltas.csv',paired)
    assert len(result)==6*len(candidates)*len(common.TEST_CONDITIONS)*3
    (destination/'completion.json').write_text(json.dumps(dict(passed=True,training_runs=6*len(SPECS),evaluated_checkpoints=6*len(candidates),
        metric_rows=len(result)),indent=2))


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    protocol=dict(variants=SPECS,seeds=[0,1,2],tasks=['stargan','vqgan'],epochs=100,
        checkpoint='validation ACC; ties lower FPR then earlier epoch',lr=.001,batch_size=256,
        primary_threshold='validation_real_fpr_1pct',other_thresholds=['original','validation_real_fpr_5pct'],
        feature_budget='all-three-view variants use 3 views per batch',
        phase_order='train all candidates before test evaluation',
        interpretation='Exploratory trials on historically inspected tests. Prespecified grid; do not select hyperparameters separately for each test direction.',
        augmentation='original/jpeg80/resize50 historical verified cache; no new generator data')
    path=OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol,indent=2))
    rows={s:common.read_rows(common.DATA_ROOT,s) for s in ['train','val','test']}
    check_disjoint(rows)
    provenance=common.training_provenance(common.OUT_ROOT,common.DATA_ROOT)
    train_features={c:torch.from_numpy(common.load_features(common.OUT_ROOT,common.DATA_ROOT,'train',c)) for c in CONDITIONS}
    val_features={c:torch.from_numpy(common.load_features(common.OUT_ROOT,common.DATA_ROOT,'val',c)) for c in CONDITIONS}
    for task in ['stargan','vqgan']:
        indices={s:task_indices(rows[s],task,s) for s in ['train','val']}
        features={'train':{c:v[indices['train']] for c,v in train_features.items()},
                  'val':{c:v[indices['val']] for c,v in val_features.items()}}
        labels={s:np.array([int(rows[s][int(i)]['Target']) for i in indices[s]]) for s in indices}
        records={s:[rows[s][int(i)]['sha256'] for i in indices[s]] for s in indices}
        for variant,spec in SPECS.items():
            for seed in [0,1,2]:
                fit(task,variant,seed,spec,features,labels,records,provenance)
    print('All training runs finished; starting fixed-rule evaluation',flush=True)
    test_features={c:torch.from_numpy(common.load_features(common.OUT_ROOT,common.DATA_ROOT,'test',c)) for c in common.TEST_CONDITIONS}
    evaluate(val_features,test_features,rows)
    evaluate(val_features,test_features,rows,terminal_only=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
