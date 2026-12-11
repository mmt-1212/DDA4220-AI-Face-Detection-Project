"""Paired, group-reduced layer probes and archived multilayer-head replay."""
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'source'))
sys.path.insert(1,str(OUT.parent/'audit_fusion'))
from face_detection.models import build_head
import diagnose as a

CONDITIONS=['original','jpeg80','resize200','resize200_jpeg80']
NAMES={'imdb_wiki':'real','STARGAN':'stargan','taming_transformer_VQGAN':'vqgan'}


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def load_features(condition):
    arrays=[np.load(p) for p in sorted((OUT/'features'/condition).glob('*.npz'))]
    layers=np.concatenate([p['layers'] for p in arrays]).astype(np.float32)
    final=np.concatenate([p['final'] for p in arrays]).astype(np.float32)
    assert layers.shape==(720,24,1024) and final.shape==(720,768)
    return layers,final


def main():
    assert (OUT/'extraction_complete.json').exists(),'Wait for extraction to finish.'
    torch.set_num_threads(4)
    a.common.configure_weights(a.ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    rows=list(csv.DictReader((OUT/'sample_manifest.csv').open()))
    split=np.array([r['split'] for r in rows]);source=np.array([NAMES[r['source']] for r in rows])
    data={c:load_features(c) for c in CONDITIONS}
    # Independently check row alignment against the archived final feature cache.
    parity=[]
    for s in ['train','val','test']:
        old=a.common.load_features(a.CACHE,a.DATA,s,'original')
        inds=np.flatnonzero(split==s)
        cached=old[[int(rows[int(i)]['manifest_index']) for i in inds]]
        fresh=data['original'][1][inds]
        similarities=(unit(cached)*unit(fresh)).sum(1)
        parity.append(dict(split=s,n=len(inds),minimum_cosine=float(similarities.min()),
            mean_absolute_error=float(np.abs(cached-fresh).mean())))
        assert similarities.min()>.9999
    a.write_csv(OUT/'fresh_feature_parity.csv',parity)
    results=[]; geometry=[]; centroid_metrics=[]; score_quantiles=[]
    # These are small diagnostic probes, not replacements for the full-data main models.
    # Every layer/regularizer is reported; none is selected on held-out-generator test labels.
    for condition in CONDITIONS:
        layers,final=data[condition]
        representations=[(f'layer_{i+1:02d}',layers[:,i,:]) for i in range(24)]
        representations += [('layer_mean',layers.mean(1)),('final_768',final)]
        for name,raw in representations:
            z=unit(raw)
            centers={n:z[(split=='train')&(source==n)].mean(0) for n in ['real','stargan','vqgan']}
            ds=centers['stargan']-centers['real'];dv=centers['vqgan']-centers['real']
            geometry.append(dict(condition=condition,representation=name,
                cosine_star_real_vs_vq_real=float(unit(ds)@unit(dv)),
                star_real_center_distance=float(np.linalg.norm(ds)),vq_real_center_distance=float(np.linalg.norm(dv))))
            for task in ['stargan','vqgan']:
                tr=(split=='train')&((source=='real')|(source==task))
                va=(split=='val')&((source=='real')|(source==task))
                ytrain=(source[tr]==task).astype(float)
                yval=(source[va]==task).astype(int)
                for alpha in [.1,1.,10.]:
                    model=Ridge(alpha=alpha,fit_intercept=True,solver='cholesky')
                    model.fit(z[tr],ytrain)
                    cutoff,_,_,_=a.common.best_threshold(yval,model.predict(z[va]))
                    if alpha==1. and name in ['layer_16','layer_19','layer_24','layer_mean','final_768']:
                        for s in ['train','val','test']:
                            for n in ['real','stargan','vqgan']:
                                score=model.predict(z[(split==s)&(source==n)])
                                q=np.quantile(score,[.01,.25,.5,.75,.99])
                                score_quantiles.append(dict(condition=condition,representation=name,task=task,split=s,source=n,
                                    validation_threshold=cutoff,**{k:float(v) for k,v in zip(['q01','q25','q50','q75','q99'],q)}))
                    for target in ['stargan','vqgan']:
                        te=(split=='test')&((source=='real')|(source==target))
                        y=(source[te]==target).astype(int)
                        metrics=a.get_metrics(y,model.predict(z[te]),cutoff)
                        results.append(dict(train_condition=condition,test_condition=condition,task=task,test_fake=target,
                            relation='seen' if target==task else 'unseen',representation=name,alpha=alpha,threshold=cutoff,**metrics))
                    # Same original-trained probe, untouched cutoff, applied to paired processed versions.
                    if condition=='original' and alpha==1.:
                        for transfer in CONDITIONS[1:]:
                            other_layers,other_final=data[transfer]
                            if name=='final_768':other=other_final
                            elif name=='layer_mean':other=other_layers.mean(1)
                            else:other=other_layers[:,int(name.split('_')[1])-1,:]
                            for target in ['stargan','vqgan']:
                                te=(split=='test')&((source=='real')|(source==target))
                                y=(source[te]==target).astype(int)
                                metrics=a.get_metrics(y,model.predict(unit(other[te])),cutoff)
                                results.append(dict(train_condition=condition,test_condition=transfer,task=task,test_fake=target,
                                    relation='seen' if target==task else 'unseen',representation=name,alpha=alpha,threshold=cutoff,**metrics))
                direction=centers[task]-centers['real']
                for target in ['stargan','vqgan']:
                    te=(split=='test')&((source=='real')|(source==target))
                    y=(source[te]==target).astype(int)
                    score=z[te]@direction
                    centroid_metrics.append(dict(condition=condition,representation=name,task=task,test_fake=target,
                        roc_auc=a.roc_auc_score(y,score)))
        print('PROBES',condition,flush=True)
    a.write_csv(OUT/'layer_probe_metrics.csv',results)
    a.write_csv(OUT/'layer_geometry.csv',geometry)
    a.write_csv(OUT/'centroid_probe_metrics.csv',centroid_metrics)
    a.write_csv(OUT/'probe_score_quantiles.csv',score_quantiles)
    peer_metrics=[]; peer_quantiles=[]; alpha_records=[]
    cutrows=list(csv.DictReader((a.OUT/'validation_thresholds.csv').open()))
    for group,task,head,target in a.GROUPS:
        if task=='both':continue
        with zipfile.ZipFile(a.PEER/f'group-{group:02d}-{task}-{head}.zip') as archive:
            for seed in [0,1,2]:
                cp=torch.load(io.BytesIO(archive.read(f'runs/{task}/{head}/mixed3/seed{seed}/head.pt')),weights_only=True)
                model=build_head(head,input_dim=1024);model.load_state_dict(cp['state']);model.eval()
                cut={r['rule']:float(r['threshold']) for r in cutrows if r['task']==task and r['head']==head and int(r['seed'])==seed}
                if head=='rine':
                    weights=model.alpha.softmax(dim=1).detach().numpy()[0]
                    for i,w in enumerate(weights.mean(1)):
                        alpha_records.append(dict(task=task,seed=seed,layer=i+1,mean_channel_weight=float(w)))
                for condition in CONDITIONS:
                    with torch.inference_mode():
                        score=model(torch.from_numpy(data[condition][0])).squeeze(-1).numpy()
                    for s in ['val','test']:
                        for name in ['real','stargan','vqgan']:
                            q=np.quantile(score[(split==s)&(source==name)],[.01,.25,.5,.75,.99])
                            peer_quantiles.append(dict(task=task,head=head,seed=seed,condition=condition,split=s,source=name,
                                **{k:float(v) for k,v in zip(['q01','q25','q50','q75','q99'],q)}))
                    for fake in ['stargan','vqgan']:
                        te=(split=='test')&((source=='real')|(source==fake))
                        y=(source[te]==fake).astype(int)
                        for rule in ['original','validation_real_fpr_1pct']:
                            peer_metrics.append(dict(task=task,head=head,seed=seed,condition=condition,test_fake=fake,
                                relation='seen' if fake==task else 'unseen',rule=rule,
                                **a.get_metrics(y,score[te],cut[rule])))
                print('PEER',task,head,seed,flush=True)
    a.write_csv(OUT/'sample_peer_metrics.csv',peer_metrics)
    a.write_csv(OUT/'sample_peer_quantiles.csv',peer_quantiles)
    a.write_csv(OUT/'rine_layer_weights.csv',alpha_records)
    protocol=dict(n_images=720,independent_per_source=dict(train=96,val=48,test=96),
        probes='L2-normalized frozen features; ridge regression with intercept, targets 0/1, alpha .1/1/10.',
        central_probe_alpha=1.,threshold='Balanced known-source validation ACC maximum using existing tie rules.',
        reporting='All 24 layers + mean + projected final are reported. Test-informed layer choices are exploratory.',
        matched='Train, validate, test under each identical processing condition.',
        transfer='Additionally original-trained alpha1 probes are tested on the other 3 paired conditions, retaining original cutoff.',
        peer='Full-data pretrained multi_mlp/RINE heads, including original full-data validation cutoffs; no retraining.',
        limitations='One group-reduced sample; limited identities; content and prior JPEG loss remain unmatched; no causal attribution to generator architecture.')
    (OUT/'layer_analysis_protocol.json').write_text(json.dumps(protocol,indent=2))
    (OUT/'analysis_complete.json').write_text(json.dumps(dict(passed=True,probe_metric_rows=len(results),peer_metric_rows=len(peer_metrics)),indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
