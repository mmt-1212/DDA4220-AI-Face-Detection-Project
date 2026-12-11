"""Full-data MLP ablations: vary layer pooling and normalization, keep training fixed."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

OUT=Path(__file__).resolve().parent
LOCAL=OUT.parents[1]
REVIEW=OUT.parents[2]
WORKSPACE=OUT.parents[3]
sys.path.insert(0,str(LOCAL/'source'))
from face_detection import common
from face_detection.models import build_head
from face_detection.tasks import task_indices,check_disjoint
from face_detection.train import epoch_matrix
sys.path.insert(1,str(LOCAL/'audit_fusion'))
import diagnose as audit

DATA=WORKSPACE/'midterm/01期中数据集'
OLD=WORKSPACE/'midterm/results'
BASE=REVIEW/'results/basic_linear_mlp/final_six_20261202'
REPRESENTATIONS=['final_768','all_01_24','middle_12_22']
NORMALIZATIONS=['raw','unit18']
CONDITIONS=common.MODEL_SELECT_CONDITIONS
PROTO=json.loads((OUT/'protocol.json').read_text())
PROTO_SHA=common.file_digest(OUT/'protocol.json')


def initialize():
    torch.set_num_threads(4)
    common.configure_weights(WORKSPACE/'AI-Face-FairnessBench/weights/univfd')


def wait_pair(split,condition):
    path=common.feats_dir(OUT,True)/f'{split}__{condition}.ids.json'
    last=0
    while not path.exists():
        if time.monotonic()-last>60:
            print('WAIT for complete feature pair',split,condition,flush=True)
            last=time.monotonic()
        time.sleep(5)


def features(split,condition,need_layers=True):
    """Verify full caches, then pool saved FP16 layer tokens in FP32."""
    final=common.load_features(OLD,DATA,split,condition)
    result={'final_768':final}
    if not need_layers:return result
    wait_pair(split,condition)
    metadata=common.feature_metadata(OUT,DATA,split,condition,True)
    identity=common.json_digest(metadata)
    pooled=OUT/'pooled_features';pooled.mkdir(exist_ok=True)
    path=pooled/f'{split}__{condition}.npz'
    done=path.with_suffix('.json')
    if path.exists() and done.exists():
        record=json.loads(done.read_text())
        assert record['multilayer_contract_sha256']==identity
        assert record['sha256']==common.file_digest(path)
        with np.load(path) as archive:
            result.update({k:archive[k] for k in ['all_01_24','middle_12_22']})
        return result
    layers=common.load_features(OUT,DATA,split,condition,True)
    all_layers=np.empty((len(layers),1024),dtype=np.float32)
    middle=np.empty_like(all_layers)
    for begin in range(0,len(layers),512):
        chunk=layers[begin:begin+512].astype(np.float32)
        all_layers[begin:begin+len(chunk)]=chunk.mean(1)
        middle[begin:begin+len(chunk)]=chunk[:,11:22].mean(1)
    np.savez(path,all_01_24=all_layers,middle_12_22=middle)
    common.atomic_json(done,dict(multilayer_contract_sha256=identity,sha256=common.file_digest(path),
        ids=metadata['sha256'],pooling='FP32 arithmetic mean of saved FP16 tokens, 1-based layers 1:24 and 12:22 inclusive.'))
    result.update(all_01_24=all_layers,middle_12_22=middle)
    return result


def transform(x,normalization):
    if normalization=='raw':return x
    return (18*x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)).astype(np.float32)


def score(model,x):
    with torch.inference_mode():
        return model(x).squeeze(-1).numpy().astype(np.float64)


def run_directory(task,representation,normalization,seed):
    return OUT/'runs'/task/representation/normalization/f'seed{seed}'


def fit(task,representation,normalization,seed,all_features,rows):
    directory=run_directory(task,representation,normalization,seed)
    if (directory/'head.pt').exists() and (directory/'epoch100.pt').exists():
        cp=torch.load(directory/'head.pt',weights_only=True)
        assert cp['protocol_sha256']==PROTO_SHA
        print('REUSE',task,representation,normalization,seed,flush=True)
        return
    inds={s:task_indices(rows[s],task,s,PROTO['selection_seed']) for s in ['train','val']}
    x={s:{c:torch.from_numpy(transform(all_features[s][c][representation][inds[s]],normalization)) for c in CONDITIONS} for s in inds}
    y={s:np.array([int(r['Target']) for r in rows[s]])[inds[s]] for s in inds}
    train_y=torch.from_numpy(y['train']).float();val_y=np.tile(y['val'],3)
    input_dim=x['train']['original'].shape[1]
    torch.manual_seed(seed)
    model=build_head('mlp',input_dim=input_dim,hidden_dim=256)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    shuffle=torch.Generator().manual_seed(seed)
    augmentation_rng=torch.Generator().manual_seed(seed+10000)
    history=[];best_key=None;started=time.monotonic()
    for epoch in range(1,101):
        model.train()
        current=epoch_matrix(x['train'],'mixed3',augmentation_rng)
        order=torch.randperm(len(current),generator=shuffle)
        total=0.
        for begin in range(0,len(current),256):
            batch=order[begin:begin+256]
            loss=F.binary_cross_entropy_with_logits(model(current[batch]).squeeze(-1),train_y[batch])
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward();optimizer.step()
            total+=float(loss.detach())*len(batch)
        model.eval()
        val_score=np.concatenate([score(model,x['val'][c]) for c in CONDITIONS])
        cutoff,acc,tpr,fpr=common.best_threshold(val_y,val_score)
        val_bce=float(F.binary_cross_entropy_with_logits(torch.from_numpy(val_score),torch.from_numpy(val_y).double()))
        history.append(dict(epoch=epoch,train_bce=total/len(current),val_acc=acc,val_tpr=tpr,val_fpr=fpr,val_bce=val_bce,threshold=cutoff))
        key=(acc,-fpr,-epoch)
        if best_key is None or key>best_key:
            best_key=key;best_epoch=epoch;best_cutoff=cutoff
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    metadata=dict(protocol_sha256=PROTO_SHA,task=task,representation=representation,normalization=normalization,
        seed=seed,input_dim=input_dim,hidden_dim=256,n_parameters=sum(p.numel() for p in model.parameters()),
        train_hashes=[rows['train'][int(i)]['sha256'] for i in inds['train']],
        val_hashes=[rows['val'][int(i)]['sha256'] for i in inds['val']],
        train_indices=inds['train'].tolist(),val_indices=inds['val'].tolist(),
        epochs=100,batch_size=256,lr=.001,weight_decay=.0001,loss='BCE mean',augmentation='mixed3',
        training_device='cpu',threads=4,train_seconds=time.monotonic()-started,
        backbone_sha256=common.backbone_digest(),validation_acc=best_key[0])
    directory.mkdir(parents=True,exist_ok=True)
    for filename,state,epoch,threshold in [('head.pt',best_state,best_epoch,best_cutoff),
            ('epoch100.pt',{k:v.detach().clone() for k,v in model.state_dict().items()},100,cutoff)]:
        cp=dict(metadata,state=state,selected_epoch=epoch,threshold=threshold)
        tmp=directory/(filename+'.tmp');torch.save(cp,tmp);tmp.replace(directory/filename)
    audit.write_csv(directory/'history.csv',history)
    common.atomic_json(directory/'config.json',dict(metadata,selected_epoch=best_epoch,threshold=best_cutoff))
    print('TRAIN',task,representation,normalization,seed,'best_epoch',best_epoch,'seconds',round(metadata['train_seconds'],1),flush=True)


def train_all(rows):
    # Start the final-feature controls while the independent GPU extractor works.
    values={s:{c:features(s,c,need_layers=False) for c in CONDITIONS} for s in ['train','val']}
    for representation in REPRESENTATIONS:
        if representation!='final_768':
            for s in ['train','val']:
                for c in CONDITIONS:
                    if representation not in values[s][c]:values[s][c]=features(s,c)
        for task in PROTO['tasks']:
            for normalization in NORMALIZATIONS:
                for seed in PROTO['seeds']:fit(task,representation,normalization,seed,values,rows)
    common.atomic_json(OUT/'training_complete.json',dict(passed=True,n_runs=36,n_snapshots=72,protocol_sha256=PROTO_SHA))
    return values


def evaluate(rows,validation):
    metrics=[];cut_records=[];baseline_replay=[]
    # Validate all required test pairs before reading any test scores.
    test={c:features('test',c) for c in common.TEST_CONDITIONS}
    sources=np.array([r['source'] for r in rows['test']])
    y_all=np.array([int(r['Target']) for r in rows['test']])
    with gzip.open(OUT/'test_scores.csv.gz','wt',newline='') as tf,gzip.open(OUT/'validation_scores.csv.gz','wt',newline='') as vf:
        names=['task','representation','normalization','seed','snapshot','condition','image_id','source','y_true','score']
        tw=csv.DictWriter(tf,names);tw.writeheader();vw=csv.DictWriter(vf,names);vw.writeheader()
        for task in PROTO['tasks']:
            vi=task_indices(rows['val'],task,'val',PROTO['selection_seed'])
            for representation in REPRESENTATIONS:
                for normalization in NORMALIZATIONS:
                    for seed in PROTO['seeds']:
                        for filename,snapshot in [('head.pt','val_selected'),('epoch100.pt','epoch100')]:
                            cp=torch.load(run_directory(task,representation,normalization,seed)/filename,weights_only=True)
                            assert cp['protocol_sha256']==PROTO_SHA
                            model=build_head('mlp',cp['input_dim'],256);model.load_state_dict(cp['state']);model.eval()
                            key=dict(task=task,representation=representation,normalization=normalization,seed=seed,snapshot=snapshot)
                            val=[]
                            for c in CONDITIONS:
                                vx=torch.from_numpy(transform(validation['val'][c][representation][vi],normalization))
                                vs=score(model,vx)
                                for i,value in zip(vi,vs):
                                    row=rows['val'][int(i)]
                                    item=dict(condition=c,image_id=row['sha256'],source=row['source'],y_true=int(row['Target']),score=float(value))
                                    vw.writerow({**key,**item})
                                    val.append(dict(condition=c,image_id=row['sha256'],y_true=int(row['Target']),logit_fake=float(value)))
                            cuts=audit.thresholds(val,cp['threshold'])
                            rules=['original','validation_real_fpr_1pct','validation_real_fpr_5pct']
                            for rule in rules:
                                cut_records.append(dict(**key,rule=rule,epoch=cp['selected_epoch'],threshold=cuts[rule]))
                            for c in common.TEST_CONDITIONS:
                                scores=score(model,torch.from_numpy(transform(test[c][representation],normalization)))
                                tw.writerows(dict(**key,condition=c,image_id=r['sha256'],source=r['source'],y_true=int(r['Target']),score=float(value)) for r,value in zip(rows['test'],scores))
                                for target,source in [('stargan','STARGAN'),('vqgan','taming_transformer_VQGAN')]:
                                    select=(y_all==0)|(sources==source)
                                    for rule in rules:
                                        metrics.append(dict(**key,test_fake=target,relation='seen' if target==task else 'unseen',condition=c,
                                            rule=rule,epoch=cp['selected_epoch'],**audit.get_metrics(y_all[select],scores[select],cuts[rule])))
                            if representation=='final_768' and normalization=='raw' and snapshot=='val_selected':
                                old=torch.load(BASE/'runs'/task/'mlp/mixed3'/f'seed{seed}'/'head.pt',weights_only=True)
                                difference=max(float((cp['state'][k]-old['state'][k]).abs().max()) for k in old['state'])
                                assert cp['train_hashes']==old['train_hashes'] and cp['val_hashes']==old['val_hashes']
                                assert difference==0 and cp['selected_epoch']==old['best_epoch']
                                baseline_replay.append(dict(task=task,seed=seed,state_max_error=difference,old_epoch=old['best_epoch'],new_epoch=cp['selected_epoch']))
                            print('EVAL',task,representation,normalization,seed,snapshot,flush=True)
    audit.write_csv(OUT/'metrics.csv',metrics)
    audit.write_csv(OUT/'thresholds.csv',cut_records)
    audit.write_csv(OUT/'baseline_replay.csv',baseline_replay)
    summarize(metrics)
    common.atomic_json(OUT/'evaluation_complete.json',dict(passed=True,metrics=len(metrics),baseline_replay=baseline_replay,protocol_sha256=PROTO_SHA))


def summarize(metrics):
    groups=defaultdict(list)
    keys=['task','representation','normalization','snapshot','test_fake','relation','rule']
    for r in metrics:groups[tuple(r[k] for k in keys)].append(r)
    output=[]
    for key,part in groups.items():
        for scope,allowed in [('eight_condition_mean',common.TEST_CONDITIONS),('original',['original']),('common_unseen_processing',common.UNSEEN_COMMON)]:
            entry=dict(zip(keys,key),condition_scope=scope)
            for metric in ['acc','balanced_accuracy','roc_auc','ap','f1','tpr','fpr']:
                per_seed=[np.mean([r[metric] for r in part if r['seed']==seed and r['condition'] in allowed]) for seed in PROTO['seeds']]
                entry[metric+'_mean']=float(np.mean(per_seed));entry[metric+'_sd']=float(np.std(per_seed,ddof=1))
            output.append(entry)
    audit.write_csv(OUT/'overview.csv',output)
    paired=[]
    for task in PROTO['tasks']:
        for normalization in NORMALIZATIONS:
            for snapshot in ['val_selected','epoch100']:
                for rule in ['original','validation_real_fpr_1pct','validation_real_fpr_5pct']:
                    for reference in ['all_01_24','final_768']:
                        for seed in PROTO['seeds']:
                            part=[r for r in metrics if r['task']==task and r['normalization']==normalization and r['snapshot']==snapshot and r['rule']==rule and r['relation']=='unseen' and r['seed']==seed]
                            entry=dict(task=task,normalization=normalization,snapshot=snapshot,rule=rule,seed=seed,candidate='middle_12_22',reference=reference)
                            for metric in ['acc','balanced_accuracy','roc_auc','tpr','fpr']:
                                entry[metric+'_delta']=float(np.mean([r[metric] for r in part if r['representation']=='middle_12_22'])-np.mean([r[metric] for r in part if r['representation']==reference]))
                            paired.append(entry)
    audit.write_csv(OUT/'paired_deltas.csv',paired)


def main():
    initialize()
    rows={s:common.read_rows(DATA,s) for s in ['train','val','test']};check_disjoint(rows)
    values=train_all(rows)
    evaluate(rows,values)


if __name__=='__main__':main()
