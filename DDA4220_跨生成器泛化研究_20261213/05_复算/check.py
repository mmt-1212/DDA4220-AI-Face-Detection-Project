from pathlib import Path
import csv,os,zipfile
O=Path(__file__).resolve().parent
for p,n in [('metrics',112),('operating',304),('processing',304),('pilot_scores',6400),('small_ids',872),('small_metrics',1900),('rine',36),('crossfit',864)]:
    with (O/(p+'.csv')).open(encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==n,p
with (O/'small_summary.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
for train in ['star','vq']:
    for rep in ['final','final_norm','L18','L19','L20','L24','L19raw','norm_only']:
        for e in ([50,100,200] if rep=='L19' else [0] if rep=='norm_only' else [100]):
            rr=[r for r in rows if r['train']==train and r['rep']==rep and int(r['epoch'])==e and r['source']!=train]
            print(train,rep,e,' '.join('%.2f/%.2f'%(100*float(r['auc']),100*float(r['tpr'])) for r in rr),round(100*float(rr[0]['fpr']),2))



def read_table(name):
    with (O/(name+'.csv')).open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))
for name,count in [('e6_audit',6),('e6_validation',108),('e6_conditions',288),('e6_scores',7398),('e6_external',324),('external_manifest',1169),('extended_pilot_scores',79225),('extended_small_metrics',1900)]:
    assert len(read_table(name))==count,name
for r in read_table('e6_conditions'):
    if r['budget']=='0.01':
        prev=next(v for v in read_table('operating') if v['task']==r['task'] and v['seed']==r['seed'] and v['condition']==r['condition'] and v['model']=='epoch100' and v['rule']=='validation_real_fpr_1pct')
        assert all(abs(float(r[k])-float(prev[k]))<1e-9 for k in ['tpr','fpr','acc','ba'])
for r in read_table('compare_summary'):
    if r['head']=='L19' and r['part'] in ['all','extra']:
        item=next(v for v in read_table('e6_summary') if v['budget']=='0.01' and all(r[k]==v[k] for k in ['task','source','part']))
        assert all(abs(float(r[k])-float(item[k]))<1e-9 for k in ['tpr','fpr','auc','acc'])
old={(r['train'],r['rep'],r['seed'],r['source'],r['epoch']):r for r in read_table('small_metrics')}
for r in read_table('extended_small_metrics'):
    if r['source'] in ['star','vq']:
        prev=old[r['train'],r['rep'],r['seed'],r['source'],r['epoch']]
        assert all(abs(float(r[k])-float(prev[k]))<1e-7 for k in ['tpr','fpr','auc'])
print('Verified all E6 primary operating points, external counts, replay and small controls')
