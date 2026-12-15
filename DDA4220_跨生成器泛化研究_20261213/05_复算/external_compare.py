"""Paired descriptive external analyses. Bootstrap over image IDs, retaining seeds."""
import csv,gzip
import numpy as np
from cpu_features import read,save,O,B,sha,P
from e6 import H,groups,evaluate
rng=np.random.default_rng(4220)
pilot={r['image_id'] for r in read(O/'pilot_ids.csv')}
commercial={sha(P/r['Image Path']):r['Image Path'].split('/')[2] for r in read(P/'commercial.csv') if r['Target']=='1'}
def partitions(source,ids):
    yield 'all',np.ones(len(ids),dtype=bool)
    yield 'extra',np.array([h not in pilot for h in ids])
    if source=='commercial':
        for name in sorted(set(commercial.values())):
            yield name,np.array([commercial[h]==name for h in ids])
def interval(x):
    p=x.mean(0)
    low,high=np.quantile(p[rng.integers(len(p),size=(3000,len(p)))].mean(1),[.025,.975])
    return dict(mean=p.mean(),low=low,high=high)
with gzip.open(H,'rt') as f:
    raw=groups((r for r in csv.DictReader(f) if r['snapshot']=='epoch100' and r['condition']=='original' and r['y_true']=='0'),'task seed')
scores=read(O/'extended_pilot_scores.csv')
for r in read(O/'e6_scores.csv'):
    if r['source']!='real':scores.append(dict(r,head='L19',score=r['logit']))
for (task,seed),rs in raw.items():
    scores.extend(dict(task=task,seed=seed,head='L19',source='real',image_id=r['image_id'],score=r['score']) for r in rs)
detail=[];pred={};intervals=[]
def ordered(rows):
    a=sorted(rows,key=lambda r:r['image_id'])
    ids=[r['image_id'] for r in a]
    assert len(ids)==len(set(ids))
    return ids,np.array([float(r['score']) for r in a])
for (task,head,seed),rs in groups(scores,'task head seed').items():
    pools=groups(rs,'source')
    ids,real=ordered(pools['real',])
    assert len(real)==2000
    for source,n in [('sd',500),('palette',500),('commercial',169)]:
        fakeids,fake=ordered(pools[source,])
        assert len(fake)==n
        cut=float(pools[source,][0]['cut'])
        for part,mask in partitions(source,fakeids):
            sub=fake[mask]
            key=(task,head,source,part)
            pred.setdefault(key,[]).append((sub>=cut).astype(float))
            info=dict(task=task,head=head,seed=seed,source=source,part=part,n=len(sub))
            ordered_real=np.sort(real)
            diag={f'roc_{k}pct':np.mean(sub>ordered_real[-20*k-1]) for k in [1,5]}
            detail.append(dict(**info,**evaluate(real,sub,cut),**diag))
save('compare_detail.csv',detail)
summary=[]
for key,rs in groups(detail,'task head source part n').items():
    row=dict(zip('task head source part n'.split(),key))
    assert len(rs)==(1 if row['task']=='public' else 3)
    for metric in ['auc','tpr','fpr','acc','ba','roc_1pct','roc_5pct']:
        v=[r[metric] for r in rs]
        row[metric]=np.mean(v)
        row[metric+'_sd']=np.std(v,ddof=1) if len(v)>1 else ''
    summary.append(row)
save('compare_summary.csv',summary)
for (task,head,source,part),values in pred.items():
    if head!='L19':continue
    for other in ['zero','linear','mlp','multi_mlp','rine']:
        delta=np.array(values)-(0 if other=='zero' else np.array(pred[task,other,source,part]))
        intervals.append(dict(task=task,comparison='L19-minus-'+other,source=source,part=part,n=delta.shape[1],**interval(delta)))
save('external_intervals.csv',intervals)
small=read(O/'extended_small_predictions.csv')
cuts={(r['train'],r['rep'],r['seed']):float(r['cutoff']) for r in read(O/'extended_small_metrics.csv') if r['epoch']=='100' and r['source']=='sd'}
out=[]
for (task,src),rs in groups((r for r in small if r['source'] in ['sd','palette','commercial'] and r['rep'] in ['L18','L19','L20']),'train source').items():
    arrays={};ids=None
    for (rep,seed),rows in groups(rs,'rep seed').items():
        cur,x=ordered([dict(r,score=r['logit']) for r in rows])
        if ids is not None:assert cur==ids
        ids=cur
        arrays.setdefault(rep,[]).append((x>=cuts[task,rep,seed]).astype(float))
    for part,mask in partitions(src,ids):
        values={k:np.array(v)[:,mask] for k,v in arrays.items()}
        out.append(dict(task=task,source=src,part=part,n=int(mask.sum()),**{k:v.mean() for k,v in values.items()},**interval(values['L18']-values['L19'])))
save('small_layer_deltas.csv',out)
