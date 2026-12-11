"""Diagnostic scalar baseline: use only feature length, no neural head."""
import numpy as np
import run_ablation as run
from monitor_conditions import ready_features


def main():
    run.initialize()
    run.common.atomic_json(run.OUT/'norm_probe_protocol.json',dict(
        purpose='Determine whether source transfer can be explained by feature-vector length alone.',
        score='sign * L2_norm(raw feature); sign determined ONLY by known-fake versus real training means pooled over the 3 training views.',
        thresholds='Same known-source validation ACC, validation-real 1% and 5% rules as MLP.',
        seeds='None: deterministic scalar diagnostic, not a learned MLP.',
        changed_main_protocol=False))
    rows={s:run.common.read_rows(run.DATA,s) for s in ['train','val','test']}
    train={c:ready_features('train',c) for c in run.CONDITIONS}
    val={c:ready_features('val',c) for c in run.CONDITIONS}
    candidates=[];fitting=[]
    for task in run.PROTO['tasks']:
        ti=run.task_indices(rows['train'],task,'train');vi=run.task_indices(rows['val'],task,'val')
        ty=np.tile([int(rows['train'][int(i)]['Target']) for i in ti],3)
        for rep in run.REPRESENTATIONS:
            norms=np.concatenate([np.linalg.norm(train[c][rep][ti],axis=1) for c in run.CONDITIONS])
            delta=float(norms[ty==1].mean()-norms[ty==0].mean());sign=float(np.sign(delta))
            assert sign!=0
            records=[]
            for c in run.CONDITIONS:
                scores=sign*np.linalg.norm(val[c][rep][vi],axis=1)
                records += [dict(condition=c,y_true=int(rows['val'][int(i)]['Target']),logit_fake=float(s)) for i,s in zip(vi,scores)]
            vy=np.array([r['y_true'] for r in records]);vs=np.array([r['logit_fake'] for r in records])
            cutoff,*_=run.common.best_threshold(vy,vs)
            cuts=run.audit.thresholds(records,cutoff)
            candidates.append((task,rep,sign,cuts))
            fitting.append(dict(task=task,representation=rep,sign=sign,train_fake_minus_real_mean_length=delta,
                train_auc=run.audit.roc_auc_score(ty,sign*norms),**cuts))
    y=np.array([int(r['Target']) for r in rows['test']]);source=np.array([r['source'] for r in rows['test']])
    metrics=[]
    for c in run.common.TEST_CONDITIONS:
        features=ready_features('test',c)
        for task,rep,sign,cuts in candidates:
            score=sign*np.linalg.norm(features[rep],axis=1)
            for target,name in [('stargan','STARGAN'),('vqgan','taming_transformer_VQGAN')]:
                select=(y==0)|(source==name)
                for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                    metrics.append(dict(task=task,representation=rep,condition=c,test_fake=target,
                        relation='seen' if task==target else 'unseen',rule=rule,**run.audit.get_metrics(y[select],score[select],cuts[rule])))
        run.audit.write_csv(run.OUT/'norm_probe_metrics.csv',metrics)
    run.audit.write_csv(run.OUT/'norm_probe_fitting.csv',fitting)
    summary=[]
    for task,rep,_,_ in candidates:
        for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
            part=[r for r in metrics if r['task']==task and r['representation']==rep and r['rule']==rule and r['relation']=='unseen']
            summary.append(dict(task=task,representation=rep,rule=rule,**{m:float(np.mean([r[m] for r in part])) for m in ['acc','balanced_accuracy','roc_auc','tpr','fpr']}))
    run.audit.write_csv(run.OUT/'norm_probe_overview.csv',summary)
    print('NORM PROBE COMPLETE',len(metrics),'rows',flush=True)


if __name__=='__main__':main()
