"""Summarize equal-weight test views within seed, then average seeds."""
from collections import defaultdict
from statistics import mean, stdev
from evaluate import common, here, read, save

def summarize():
    groups = defaultdict(dict)
    fields = ['tpr','fpr','acc','balanced_accuracy','auc','ap','f1','roc_tpr_fpr1']
    for filename,count in [('rine_official',16),('rine_project',16),('fusion_replay',144),('style_metrics',160)]:
        rows = read(here/(filename+'.csv'))
        assert len(rows)==count
        for r in rows:
            key = (r.get('train','ProGAN4'),r.get('model',filename),r['source'],r.get('seed',''))
            assert r['condition'] not in groups[key]
            assert int(r['tp'])+int(r['fn'])==int(r['n_fake'])
            assert int(r['fp'])+int(r['tn'])==int(r['n_real'])==2000
            assert all(0<=float(r[k])<=1 for k in fields)
            groups[key][r['condition']] = r
    summaries = defaultdict(list)
    for (train,model,source,seed),views in groups.items():
        assert set(views)==set(common.TEST_CONDITIONS)
        assert len({r.get('threshold',0) for r in views.values()})==1
        for c in [*common.TEST_CONDITIONS,'mean8']:
            selected = views.values() if c=='mean8' else [views[c]]
            summaries[train,model,source,c].append({k:mean(float(r[k]) for r in selected) for k in fields})
    output = []
    for (train,model,source,c),values in summaries.items():
        assert len(values)==(1 if train=='ProGAN4' else 3)
        row = dict(train=train,model=model,source=source,condition=c,n_runs=len(values))
        for k in fields:
            vals = [v[k] for v in values]
            row[k]=mean(vals)
            row[k+'_seed_sd']=stdev(vals) if len(vals)>1 else ''
        output.append(row)
        if c=='mean8':
            print(train,model,source,*[round(row[k]*100,3) for k in fields[:6]])
    save('summary.csv',output)

if __name__=='__main__':
    summarize()
