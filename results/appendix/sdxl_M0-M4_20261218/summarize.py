from pathlib import Path
import csv,numpy as np
p=Path(__file__).resolve().parent/'runs'
g={}
for r in csv.DictReader((p/'results.csv').open()):
 k=tuple(r[h] for h in ['model','head','view','real','fake'])
 g.setdefault(k,{})[int(r['seed'])]=[float(r[m])*100 for m in ('auc','fpr','tpr')]
assert len(g) in (4*144,5*144) and all(set(a)=={0,1,2} for a in g.values())
with (p/'summary_pct.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('model head view real fake auc fpr tpr auc_sd fpr_sd tpr_sd'.split())
 for k,a in sorted(g.items()):
  x=np.array(list(a.values()))
  w.writerow([*k,*x.mean(0),*x.std(0,ddof=1)])
for v in 'OU':
 for seed in range(3):
  def avg(m):return np.mean([g[m,'fusion',v,'celeba',s][seed][0] for s in ('flux1_dev','flux1_pro')])
  print(v,seed,'M4-M2 FLUX macro AUC pp',round(avg('M4')-avg('M2'),3))
