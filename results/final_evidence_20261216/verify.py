"""Independent count and score checks for the 192 test groups. Does not fit or tune."""
import csv,gzip,json,math,hashlib,itertools,os
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from sklearn.metrics import roc_auc_score,roc_curve
root=Path(os.getenv('DDA_WORKSPACE','.')).resolve()
d=root/'output/final_evidence_20261216'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def ident(r):return tuple(r[k] for k in ('train','arm','seed'))
def key(r):return ident(r)+(r['model'],r['rule'])
ref=read(root/'tmp/ablation_rerun/data/test.csv')
expected={t:{r['sha256']:int(r['Target']) for r in ref if r['Target']=='0' or r['source'].lower().endswith(target)} for t,target in [('stargan','vqgan'),('vqgan','stargan')]}
cal={key(r):r for r in read(d/'calibration.csv')}
stats=read(d/'internal_metrics.csv')
idx=defaultdict(list)
for r in stats:idx[ident(r)+(r['condition'],)].append(r)
assert len(idx)==192 and len(stats)==624 and len(cal)==78
prior={(r['train'],r['seed'],r['model'],r['condition']):r for r in read(root/'tmp/final_report/internal_matched.csv') if r['train']!=r['source'] and r['model'] in ('layer19','fusion')}
seen=set();n=matched=verified=0
with gzip.open(d/'internal_scores.csv.gz','rt',newline='') as f:
    for group,series in itertools.groupby(csv.DictReader(f),lambda r:ident(r)+(r['condition'],)):
        assert group not in seen;seen.add(group)
        data=list(series)
        assert len(data)==3000 and {r['image_hash']:int(r['label']) for r in data}==expected[group[0]]
        n+=len(data)
        y=np.array([int(r['label']) for r in data]);v=np.array([[float(r[k]) for k in ['score_final','score_l19','score_fusion']] for r in data]).T
        assert np.isfinite(v).all()
        c=cal[group[:3]+('fusion','fpr1')]
        assert np.allclose(v[2],((v[0]-float(c['median_final']))/float(c['iqr_final'])+(v[1]-float(c['median_l19']))/float(c['iqr_l19']))/2,rtol=0,atol=1e-10)
        for r in idx[group]:
            cut=float(cal[key(r)]['threshold']);assert cut==float(r['threshold'])
            pred=v[2 if r['model']=='fusion' else 1]
            assert int((pred[y==1]>=cut).sum())==int(r['tp'])
            assert int((pred[y==0]>=cut).sum())==int(r['fp'])
            fp,tp,_=roc_curve(y,pred,drop_intermediate=False)
            assert abs(max(tp[fp<=.01])-float(r['TPR_at_test_FPR1']))<1e-9
            assert abs(roc_auc_score(y,pred)-float(r['roc_auc']))<1e-9
            verified+=1
            if r['rule']=='fpr1' and r['arm']=='mixed3':
                old=prior[r['train'],r['seed'],r['model'],r['condition']]
                assert all(r[k]==old[k] for k in ('tp','fp','tn','fn'))
                matched+=1
assert seen==set(idx) and n==576000 and verified==624 and matched==96
assert all(float(c[k])<=.01 for c in cal.values() if c['rule']=='fpr1' for k in ['val_fpr_original','val_fpr_jpeg80','val_fpr_resize50'])
m=read(d/'training_heads.csv'); assert len(m)==48 and len(set(r['model_sha256'] for r in m))==48
assert all(len(set(r['ordered_train_sha256'] for r in m if r['train']==t))==1 for t in expected)
q=dict(test_score_rows=n,test_groups=len(seen),threshold_metric_rows=verified,matched_previous_metric_rows=matched,validation_budget_checked=True,heads=len(m),new_heads=sum(r['origin']=='new' for r in m),internal_scores_sha256=hashlib.sha256((d/'internal_scores.csv.gz').read_bytes()).hexdigest())
(d/'verification.json').write_text(json.dumps(q,indent=2)+'\n','utf8')
print(q)
