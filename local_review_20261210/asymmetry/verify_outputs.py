"""Check provenance, paired-image invariants, checkpoint selection and metric counts."""
import csv
import json
import numpy as np
import torch
from analyze_layers import OUT, CONDITIONS, load_features, a


def read(name):
    return list(csv.DictReader((OUT/name).open()))


def main():
    rows=read('sample_manifest.csv')
    assert len(rows)==720 and len({r['sha256'] for r in rows})==720
    for split in ['train','val','test']:
        original=a.common.read_rows(a.DATA,split)
        for r in rows:
            if r['split']==split:
                match=original[int(r['manifest_index'])]
                assert r['sha256']==match['sha256'] and r['source']==match['source'] and r['Target']==match['Target']
    for condition in CONDITIONS:
        shard_files=sorted((OUT/'features'/condition).glob('*.npz'))
        assert len(shard_files)==90
        for begin,path in zip(range(0,720,8),shard_files):
            metadata=json.loads(path.with_suffix('.json').read_text())
            assert metadata['ids']==[r['sha256'] for r in rows[begin:begin+8]]
            assert metadata['sha256']==a.file_hash(path)
    selected=np.array([r['source']=='taming_transformer_VQGAN' for r in rows])
    invariant=[]
    for c1,c2 in [('original','resize200'),('jpeg80','resize200_jpeg80')]:
        x=load_features(c1);y=load_features(c2)
        for i,name in enumerate(['layers','final']):
            difference=float(np.abs(x[i][selected]-y[i][selected]).max())
            assert difference==0
            invariant.append(dict(condition1=c1,condition2=c2,source='vqgan',representation=name,max_error=difference))
    metric_counts={}
    for name,count,n in [('archived_head_metrics.csv',576,3000),('layer_probe_metrics.csv',1560,192),
                         ('sample_peer_metrics.csv',192,192),('norm_intervention_metrics.csv',192,3000)]:
        result=read(name);assert len(result)==count,(name,len(result))
        for r in result:
            assert sum(int(r[k]) for k in ['tp','tn','fp','fn'])==n
            for metric in ['roc_auc','acc','balanced_accuracy','tpr','fpr']:
                assert np.isfinite(float(r[metric])) and 0<=float(r[metric])<=1
        metric_counts[name]=len(result)
    checkpoints=[]
    for task in ['stargan','vqgan']:
        for seed in [0,1,2]:
            directory=OUT/'norm_trials/runs'/task/'unit_norm_scale18'/f'seed{seed}'
            history=list(csv.DictReader((directory/'history.csv').open()))
            assert len(history)==100
            best=max(history,key=lambda r:(float(r['val_acc']),-float(r['val_fpr']),-int(r['epoch'])))
            old=torch.load(a.BASE/'runs'/task/'mlp/mixed3'/f'seed{seed}'/'head.pt',weights_only=True)
            for filename in ['head.pt','epoch100.pt']:
                cp=torch.load(directory/filename,weights_only=True)
                assert cp['train_hashes']==old['train_hashes'] and cp['val_hashes']==old['val_hashes']
                assert cp['selected_epoch']==(int(best['epoch']) if filename=='head.pt' else 100)
                assert all(torch.isfinite(v).all() for v in cp['state'].values())
                checkpoints.append(dict(task=task,seed=seed,file=filename,passed=True))
    report=dict(passed=True,images=720,image_versions=2880,shards=360,
        metric_counts=metric_counts,paired_processing_invariants=invariant,
        normalized_mlp_checkpoints=checkpoints,
        findings='VQGAN files already have 200x200 pixels; the resize-only branch must leave their extracted features unchanged, and does.')
    (OUT/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
