from pathlib import Path
from collections import defaultdict
import numpy as np,os,csv
B=Path(os.getenv('DDA_ROOT','D:/DDA4220'))
O=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
people={r['sha256']:r['source_group_id'] or r['sha256'] for r in read(B/'data/test.csv')}
rs=read(O/'persistent.csv');rng=np.random.default_rng(20261213)
rows=[]
for task in ['stargan','vqgan']:
    diffs=[]
    for y in ['0','1']:
        g=defaultdict(dict)
        for r in rs:
            if r['task']==task and r['label']==y:g[r['image_id']][r['model']]=int(r['n_positive'])/24
        grouped=defaultdict(list)
        for i,v in g.items():grouped[people[i]].append(v['epoch100']-v['val_selected'])
        ss=np.array([sum(a) for a in grouped.values()]);nn=np.array([len(a) for a in grouped.values()])
        ix=rng.integers(len(nn),size=(3000,len(nn)))
        boot=ss[ix].sum(1)/nn[ix].sum(1)
        diffs.append((ss.sum()/nn.sum(),boot))
    for metric,(d,arr) in zip(['FPR','TPR','BA','ACC'],diffs+[((diffs[1][0]-diffs[0][0])/2,(diffs[1][1]-diffs[0][1])/2),((diffs[1][0]-2*diffs[0][0])/3,(diffs[1][1]-2*diffs[0][1])/3)]):
        lo,hi=np.quantile(arr,[.025,.975]);rows.append(dict(task=task,metric=metric,delta=d,lower=lo,upper=hi))
        print(task,metric,*(round(x*100,2) for x in [d,lo,hi]))
with (O/'paired_ci.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
