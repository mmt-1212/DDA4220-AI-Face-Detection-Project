"""Expose provisional per-condition results without altering the frozen experiment."""
import argparse
import time
import numpy as np
import torch
import run_ablation as run


def ready_features(split,condition):
    # The canonical runner owns all pooled-cache writes; this monitor is read-only.
    done=run.OUT/'pooled_features'/f'{split}__{condition}.json'
    while not done.exists():time.sleep(5)
    return run.features(split,condition)


def main(epoch100=False):
    run.initialize()
    while not (run.OUT/'training_complete.json').exists():time.sleep(5)
    rows={s:run.common.read_rows(run.DATA,s) for s in ['val','test']}
    validation={c:ready_features('val',c) for c in run.CONDITIONS}
    models=[]
    for task in run.PROTO['tasks']:
        vi=run.task_indices(rows['val'],task,'val')
        for rep in run.REPRESENTATIONS:
            for norm in run.NORMALIZATIONS:
                for seed in run.PROTO['seeds']:
                    cp=torch.load(run.run_directory(task,rep,norm,seed)/('epoch100.pt' if epoch100 else 'head.pt'),weights_only=True)
                    model=run.build_head('mlp',cp['input_dim'],256);model.load_state_dict(cp['state']);model.eval()
                    val=[]
                    for c in run.CONDITIONS:
                        scores=run.score(model,torch.from_numpy(run.transform(validation[c][rep][vi],norm)))
                        val += [dict(condition=c,y_true=int(rows['val'][int(i)]['Target']),logit_fake=float(s)) for i,s in zip(vi,scores)]
                    cuts=run.audit.thresholds(val,cp['threshold'])
                    models.append((dict(task=task,representation=rep,normalization=norm,seed=seed,epoch=cp['selected_epoch']),model,cuts))
    y_all=np.array([int(r['Target']) for r in rows['test']]);sources=np.array([r['source'] for r in rows['test']])
    metrics=[];completed=[]
    for c in run.common.TEST_CONDITIONS:
        features=ready_features('test',c)
        for info,model,cuts in models:
            source='taming_transformer_VQGAN' if info['task']=='stargan' else 'STARGAN'
            select=(y_all==0)|(sources==source)
            scores=run.score(model,torch.from_numpy(run.transform(features[info['representation']][select],info['normalization'])))
            for rule in ['original','validation_real_fpr_1pct']:
                metrics.append(dict(**info,condition=c,rule=rule,**run.audit.get_metrics(y_all[select],scores,cuts[rule])))
        completed.append(c)
        prefix='provisional_epoch100' if epoch100 else 'provisional'
        run.audit.write_csv(run.OUT/(prefix+'_per_condition.csv'),metrics)
        run.common.atomic_json(run.OUT/(prefix+'_status.json'),dict(complete_conditions=completed,
            snapshot='epoch100' if epoch100 else 'val_selected',
            note='Unseen-source tests. Not the final complete report until all eight conditions are verified.'))
        print('PROVISIONAL',c,'complete_conditions',len(completed),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epoch100',action='store_true')
    main(parser.parse_args().epoch100)
