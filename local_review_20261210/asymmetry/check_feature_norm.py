"""Controlled MLP retraining after removing CLIP feature-length differences."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'training_trials'))
import run_trials as trials
a=trials.audit


def normalize(x):
    # Fixed scale 18 keeps input magnitudes near the historical CLIP features.
    return (18*x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)).astype(np.float32)


def main():
    torch.set_num_threads(4)
    a.common.configure_weights(a.ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    trials.OUT=OUT/'norm_trials';trials.OUT.mkdir(exist_ok=True)
    rows={s:a.common.read_rows(a.DATA,s) for s in ['train','val','test']}
    a.check_disjoint(rows)
    features={s:{c:normalize(a.common.load_features(a.CACHE,a.DATA,s,c)) for c in a.common.MODEL_SELECT_CONDITIONS} for s in ['train','val']}
    test={c:normalize(a.common.load_features(a.CACHE,a.DATA,'test',c)) for c in a.common.TEST_CONDITIONS}
    # Establish a separate norm-only reference using training-real/known-fake means for sign.
    norm_metrics=[]
    native_train=a.common.load_features(a.CACHE,a.DATA,'train','original')
    native_test=a.common.load_features(a.CACHE,a.DATA,'test','original')
    train_norm=np.linalg.norm(native_train,axis=1);test_norm=np.linalg.norm(native_test,axis=1)
    train_source=np.array([r['source'] for r in rows['train']]);test_source=np.array([r['source'] for r in rows['test']])
    for task,source in [('stargan','STARGAN'),('vqgan','taming_transformer_VQGAN')]:
        sign=float(np.sign(train_norm[train_source==source].mean()-train_norm[train_source=='imdb_wiki'].mean()))
        for fake in ['STARGAN','taming_transformer_VQGAN']:
            te=(test_source=='imdb_wiki')|(test_source==fake)
            y=(test_source[te]==fake).astype(int)
            norm_metrics.append(dict(task=task,test_fake=fake,roc_auc=a.roc_auc_score(y,sign*test_norm[te]),training_selected_sign=sign))
    a.write_csv(OUT/'norm_only_auc.csv',norm_metrics)
    metrics=[]
    for task in ['stargan','vqgan']:
        inds={s:a.task_indices(rows[s],task,s) for s in ['train','val']}
        subset={s:{c:torch.from_numpy(x[inds[s]]) for c,x in features[s].items()} for s in inds}
        labels={s:np.array([int(r['Target']) for r in rows[s]])[inds[s]] for s in inds}
        records={s:[rows[s][int(i)]['sha256'] for i in inds[s]] for s in inds}
        for seed in [0,1,2]:
            trials.fit(task,'unit_norm_scale18',seed,{},subset,labels,records,
                dict(intervention='All train/val/test feature vectors L2 normalized then multiplied by fixed 18; otherwise identical to archived BCE MLP.'))
            for filename,snapshot in [('head.pt','val_selected'),('epoch100.pt','epoch100')]:
                cp=torch.load(trials.OUT/'runs'/task/'unit_norm_scale18'/f'seed{seed}'/filename,weights_only=True)
                model=trials.make_model({});model.load_state_dict(cp['state']);model.eval()
                val=[]
                for c in a.common.MODEL_SELECT_CONDITIONS:
                    vs=trials.scores(model,subset['val'][c])
                    val += [dict(condition=c,y_true=labels['val'][i],logit_fake=float(v)) for i,v in enumerate(vs)]
                cuts=a.thresholds(val,cp['threshold'])
                target='vqgan' if task=='stargan' else 'stargan'
                ti=a.test_indices(rows['test'],target)
                y=np.array([int(rows['test'][int(i)]['Target']) for i in ti])
                for c,x in test.items():
                    score=trials.scores(model,torch.from_numpy(x[ti]))
                    for rule in ['original','validation_real_fpr_1pct']:
                        metrics.append(dict(task=task,seed=seed,snapshot=snapshot,condition=c,rule=rule,
                            epoch=cp['selected_epoch'],**a.get_metrics(y,score,cuts[rule])))
    a.write_csv(OUT/'norm_intervention_metrics.csv',metrics)
    summary=[]
    for task in ['stargan','vqgan']:
        for snapshot in ['val_selected','epoch100']:
            for rule in ['original','validation_real_fpr_1pct']:
                for condition in ['original','eight_condition_mean']:
                    part=[r for r in metrics if r['task']==task and r['snapshot']==snapshot and r['rule']==rule and (condition=='eight_condition_mean' or r['condition']==condition)]
                    entry=dict(task=task,snapshot=snapshot,rule=rule,condition=condition)
                    for metric in ['roc_auc','acc','balanced_accuracy','tpr','fpr']:
                        perseed=[np.mean([r[metric] for r in part if r['seed']==seed]) for seed in [0,1,2]]
                        entry[metric]=float(np.mean(perseed));entry[metric+'_sd']=float(np.std(perseed,ddof=1))
                    summary.append(entry)
    a.write_csv(OUT/'norm_intervention_overview.csv',summary)
    (OUT/'norm_intervention_protocol.json').write_text(json.dumps(dict(scale=18,formula='18*x/||x||2',
        architecture='768->256 ReLU->1 MLP',lr=.001,epochs=100,weight_decay=.0001,batch_size=256,seeds=[0,1,2],
        training='Same selected images, RNG, mixed3 views, BCE, validation epoch/threshold rule as archived MLP.',
        snapshot_controls=['Original validation selection','Fixed epoch100'],
        limitation='Removes feature-length variation only. It does not remove all source or processing cues.'),indent=2))


if __name__=='__main__':main()
