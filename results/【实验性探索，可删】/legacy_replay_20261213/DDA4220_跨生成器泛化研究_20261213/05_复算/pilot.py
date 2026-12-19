"""Exploratory external pilot. CPU. Cache is local only."""
import csv, io, zipfile
import numpy as np
import torch
from cpu_features import R, W, read, save, pilot_items, extract
from face_detection.models import build_head

torch.set_num_threads(6)
import gzip,sys
from cpu_features import B,O
expanded='--full' in sys.argv
prefix='extended_' if expanded else ''
if expanded:
    from expand import extra
    items=[(r['source'],r['image_id'],None) for r in read(O/'pilot_ids.csv')]+extra()
    assert len(items)==1233
    realset={r['sha256'] for r in read(B/'data/test.csv') if r['Target']=='0'}
    with gzip.open(next((B/'DDA4220_experiment_windows').rglob('scores.csv.gz')),'rt') as f:
        public={r['sha256']:float(r['score']) for r in csv.DictReader(f) if r['model']=='L0' and r['condition']=='original' and r['sha256'] in realset}
    assert set(public)==realset
else:items=pilot_items()
X,Z=extract(items)
cuts={(r['task'],r['head'],r['seed']):float(r['threshold']) for r in read(R/'local_review_20261210/audit_fusion/validation_thresholds.csv') if r['rule']=='validation_real_fpr_1pct'}
names=np.array([a for a,h,p in items]);results=[];scores=[]
real_ids=[h for a,h,p in items if a=='real']
def apply(head,task,seed,w,cut,known=None):
    net=build_head('linear' if head=='UnivFD' else head,768 if head in ['UnivFD','mlp','linear'] else 1024)
    net.load_state_dict(w);net.eval()
    with torch.no_grad():s=net(Z if head in ['UnivFD','mlp','linear'] else X).flatten().numpy().astype(float)
    delta=''
    if known is not None:
        old=np.array([known[h] for h in real_ids]);new=s[names=='real']
        delta=float(np.max(np.abs(old-new)))
        assert np.corrcoef(old,new)[0,1]>.99
    if expanded:
        if head=='UnivFD':
            known=public
            s=1/(1+np.exp(-s));cut=.5
            assert np.corrcoef(s[names=='real'],[public[h] for h in real_ids])[0,1]>.99
        assert set(known)==realset
        from e6 import evaluate
        for h,v in known.items():scores.append(dict(task=task,head=head,seed=seed,source='real',image_id=h,score=v,cut=cut))
        for (a,h,p),v in zip(items,s):
            if a!='real':scores.append(dict(task=task,head=head,seed=seed,source=a,image_id=h,score=v,cut=cut))
        for a in ['sd','palette','commercial']:
            results.append(dict(task=task,head=head,seed=seed,source=a,threshold=cut,**evaluate(np.array(list(known.values())),s[names==a],cut)))
        return
    for (a,h,p),v in zip(items,s):scores.append(dict(task=task,head=head,seed=seed,source=a,image_id=h,logit=v))
    for a in ['sd','palette','commercial']:
        u=s[names==a];v=s[names=='real'];d=u[:,None]-v
        results.append(dict(task=task,head=head,seed=seed,source=a,auc=np.mean(d>0)+.5*np.mean(d==0),tpr=np.mean(u>=cut),fpr=np.mean(v>=cut),threshold=cut,max_real_logit_error=delta))
apply('UnivFD','public','published',torch.load(W.parent/'fc_weights.pth',map_location='cpu',weights_only=True),0.)
for task in ['stargan','vqgan']:
    for head in ['linear','mlp','multi_mlp','rine']:
        for seed in ['0','1','2']:
            folder=f'runs/{task}/{head}/mixed3/seed{seed}/'
            if head in ['linear','mlp']:
                p=R/'results/basic_linear_mlp/final_six_20261202'/folder
                ck=(p/'head.pt').read_bytes();tab=(p/'evaluation/predictions.csv').read_bytes()
            else:
                with zipfile.ZipFile(next(R.glob(f'results/multilayer*/group-*-{task}-{head}.zip'))) as z:
                    ck=z.read(folder+'head.pt');tab=z.read(folder+'evaluation/predictions.csv')
            state=torch.load(io.BytesIO(ck),map_location='cpu',weights_only=True)['state']
            known={r['image_id']:float(r['logit_fake']) for r in csv.DictReader(io.StringIO(tab.decode())) if r['condition']=='original' and r['y_true']=='0'}
            apply(head,task,seed,state,cuts[task,head,seed],known)
save(prefix+'pilot_scores.csv',scores);save(prefix+'pilot_metrics.csv',results)
out=[]
for task,head,a in dict.fromkeys((r['task'],r['head'],r['source']) for r in results):
    group=[r for r in results if (r['task'],r['head'],r['source'])==(task,head,a)]
    out.append(dict(task=task,head=head,source=a,**{k:np.mean([r[k] for r in group]) for k in ['auc','tpr','fpr']}))
save(prefix+'pilot_summary.csv',out)
