"""Run inside operating_points/p0. No model training. Set DDA_ROOT to data folder."""
import csv,gzip,hashlib,io,zipfile,os,json
from collections import defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
R=O.parents[1]
B=Path(os.getenv('DDA_ROOT','D:/DDA4220'))
H=next((B/'roc_pr_handoff_20261213').rglob('single19_unit18_unseen_scores.csv.gz'))
M=R/'results/multilayer_six_20261203'
A=R/'local_review_20261210/asymmetry/layer_ablation'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def group(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return out
def avg(rows,keys,metrics,sd=False):
    out=[]
    for g,rs in group(rows,keys).items():
        d=dict(zip(keys,g))
        for k in metrics:
            a=[np.mean([float(r[k]) for r in v]) for v in group(rs,['seed']).values()]
            d[k]=np.mean(a)
            if sd:d[k+'_sd']=np.std(a,ddof=1) if len(a)>1 else ''
        out.append(d)
    return out
tasks=['stargan','vqgan'];snaps=['val_selected','epoch100']
conds='original jpeg90 jpeg80 jpeg70 jpeg60 resize50 webp80 resize50_jpeg70'.split()
rules=['original','validation_real_fpr_1pct','validation_real_fpr_5pct']
grid=np.linspace(0,1,1001)
def roc(y,s):
    ix=np.argsort(-s);n=np.where(np.r_[np.diff(s[ix])!=0,True])[0]+1
    tp=np.cumsum(y[ix])[n-1];fp=n-tp
    t=np.r_[0,tp/y.sum()];f=np.r_[0,fp/(len(y)-y.sum())];p=np.r_[1,tp/n]
    return (np.sum(np.diff(f)*(t[:-1]+t[1:])/2),np.sum(np.diff(t)*p[1:]),
        t[np.searchsorted(f,grid,'right')-1],np.maximum.accumulate(p[::-1])[::-1][np.searchsorted(t,grid)])
def op(y,p):
    t=p[y==1].mean();f=p[y==0].mean()
    return dict(tpr=t,fpr=f,tnr=1-f,acc=(p==y).mean(),ba=(t+1-f)/2,precision=t/(t+2*f) if t+f else 0,fp=int(p[y==0].sum()),fn=int((~p[y==1]).sum()))
def key(r):return r['task'],r['snapshot'],r['seed'],r['condition']
assert hashlib.sha256(H.read_bytes()).hexdigest()==json.loads((H.parent/'verification.json').read_text())['exported_scores_sha256']
vv={key(r):r for r in read(H.parent/'operating_metrics_validation1pct.csv')}
ee={(key(r),r['rule']):r for r in read(A/'single19/metrics.csv') if r['normalization']=='unit18' and r['relation']=='unseen'}
cuts={(r['task'],r['snapshot'],r['seed'],r['rule']):float(r['threshold']) for r in read(H.parent/'validation_thresholds.csv')}
lookup={r['sha256']:(int(r['Target']),r['source']) for r in read(B/'data/test.csv')}
assert len(lookup)==4000
ids={t:sorted(i for i,(y,src) in lookup.items() if not y or ('VQGAN' in src)==(t=='stargan')) for t in tasks}
raw=defaultdict(dict)
with gzip.open(H,'rt') as f:
    for r in csv.DictReader(f):
        i=r['image_id'];q=raw[key(r)]
        assert i not in q and lookup[i]==(int(r['y_true']),r['source'])
        q[i]=float(r['score'])
assert len(raw)==96
mid=next((B/'DDA4220_experiment_windows').rglob('scores.csv.gz'))
l0=defaultdict(dict)
with gzip.open(mid,'rt') as f:
    for r in csv.DictReader(f):
        if r['model']!='L0':continue
        i=r['sha256'];q=l0[r['condition']]
        assert i not in q and lookup[i]==(int(r['target']),r['source'])
        q[i]=float(r['score'])
assert len(l0)==8 and all(len(q)==4000 for q in l0.values())
for r in read(mid.parents[1]/'metrics/metrics.csv'):
    if r['model']=='L0' and r['thr_rule']=='0.5':
        q=l0[r['condition']];y=np.array([lookup[i][0] for i in q]);s=np.array(list(q.values()))
        assert abs(roc(y,s)[0]-float(r['auc']))<1e-7
curves=defaultdict(list);stats=[];points=[];cf=[];errors=[];shift=[]
budget=[1,5,10,20,50]
for task in tasks:
    order=ids[task];y=np.array([lookup[i][0] for i in order])
    assert len(y)==3000 and y.sum()==1000
    fold=np.zeros(len(y),int)
    for v in [0,1]:fold[y==v]=np.arange((y==v).sum())%5
    for snap in snaps+['UnivFD']:
        for seed in (['published'] if snap=='UnivFD' else ['0','1','2']):
            base=dict(task=task,model=snap,seed=seed)
            S={}
            for c in conds:
                k=(task,snap,seed,c);q=l0[c] if snap=='UnivFD' else raw[k]
                if snap!='UnivFD':assert sorted(q)==order
                s=S[c]=np.array([q[i] for i in order]);assert np.isfinite(s).all()
                auc,ap,rt,pr=roc(y,s);curves[task,snap,c].append([rt,pr]);curves[task,snap,'macro'].append([rt,pr])
                row=dict(**base,condition=c,auc=auc,ap=ap,**{'tpr_at_'+str(b):rt[b] for b in budget})
                stats.append(row)
                for rule in (['p0.5'] if snap=='UnivFD' else rules):
                    cut=.5 if snap=='UnivFD' else cuts[task,snap,seed,rule]
                    res=op(y,s>=cut);points.append(dict(**base,condition=c,rule=rule,cut=cut,**res))
                    if snap!='UnivFD':
                        check=ee[k,rule]
                        assert abs(auc-float(check['roc_auc']))<1e-8 and abs(ap-float(check['ap']))<1e-8
                        for a in ['tpr','fpr','acc','fp','fn']:assert abs(res[a]-float(check[a]))<1e-8
                        if rule==rules[1]:assert int(vv[k]['fp'])==res['fp'] and int(vv[k]['fn'])==res['fn']
            if snap=='UnivFD':continue
            cut=cuts[task,snap,seed,rules[1]]
            hit=np.stack([S[c]>=cut for c in conds])
            for v in [0,1]:
                n=hit[:,y==v].sum(0)
                errors.append(dict(**base,label=v,never=sum(n==0),always=sum(n==8),variable=sum((n>0)&(n<8))))
                for c in conds:
                    z=S[c][y==v];a=S['original'][y==v]
                    shift.append(dict(**base,condition=c,label=v,median=np.median(z),q99=np.quantile(z,.99),delta_median=np.median(z-a),up=np.mean((a<cut)&(z>=cut)),down=np.mean((a>=cut)&(z<cut))))
            # Cross-fit only for sensitivity, not a replacement for source-only validation.
            for b in [10,20,50]:
                preds={m:{c:np.zeros(len(y),bool) for c in conds} for m in ['shared3','shared8','per_view']}
                for j in range(5):
                    tr=(fold!=j)&(y==0);te=fold==j
                    qs={c:np.nextafter(np.sort(s[tr])[-1-int(1600*b/1000)],np.inf) for c,s in S.items()}
                    for c,s in S.items():
                        for m,t in [('shared3',max(qs[a] for a in ['original','jpeg80','resize50'])),('shared8',max(qs.values())),('per_view',qs[c])]:
                            preds[m][c][te]=s[te]>=t
                for m,pp in preds.items():
                    for c,p in pp.items():cf.append(dict(**base,condition=c,budget=b/1000,method=m,**op(y,p)))
for name,rs in [('metrics',stats),('operating',points),('crossfit',cf),('errors',errors),('paired',shift)]:save(name+'.csv',rs)
ms=list(stats[0])[4:];opm=list(res)
for name,rs,ks,cols in [('ranking',stats,[],ms),('points',points,['rule'],opm),('calibration',cf,['budget','method'],opm)]:
    for incl in [False,True]:
        tab=avg(rs,['task','model']+ks+(['condition'] if incl else []),cols,not incl)
        save(name+('_conditions' if incl else '')+'.csv',tab)
        if not incl:
            for r in tab:
                if name=='calibration' and (r['model']!='epoch100' or r['budget']!=.01):continue
                print(name,*[r[k] for k in ['task','model']+ks],*[round(100*r[j],2) for j in cols[:7]])
np.savez_compressed(O/'curves.npz',**{'_'.join(k):np.mean(v,axis=0) for k,v in curves.items()})

import torch
torch.set_num_threads(1)
weights=[];layer_rows=[]
for task,num in zip(tasks,[8,12]):
    for seed in range(3):
        torch.manual_seed(seed)
        torch.nn.Linear(1024,256);torch.nn.Linear(256,256)
        init=torch.randn(1,24,256).softmax(1)[0].numpy()
        with zipfile.ZipFile(next(M.glob(f'checkpoint*/group-{num:02}-seed{seed}*zip'))) as z:
            for name in z.namelist():
                if not name.endswith('.pt'):continue
                ck=torch.load(io.BytesIO(z.read(name)),map_location='cpu',weights_only=True)
                assert ck['seed']==seed and ck['task']==task
                w=ck['state']['alpha'].softmax(1)[0].numpy()
                e=ck['checkpoint_epoch'];delta=w-init
                common=dict(task=task,seed=seed,epoch=e)
                for i,a in enumerate(w):layer_rows.append(dict(**common,layer=i+1,mean=a.mean(),initial=init[i].mean(),delta=delta[i].mean()))
                weights.append(dict(**common,mass18_20=w[17:20].sum(0).mean(),mass19=w[18].mean(),max_layer_delta=np.abs(delta.mean(1)).max(),tv=.5*np.abs(delta).sum(0).mean(),entropy=-(w*np.log(w)).sum(0).mean()/np.log(24),top_changed=np.mean(np.argmax(w,0)!=np.argmax(init,0))))
assert len(weights)==36
save('rine_layers.csv',layer_rows);save('rine.csv',weights)
wr=avg(weights,['task','epoch'],list(weights[0])[3:]);save('rine_summary.csv',wr)
for r in wr:
    if r['epoch'] in [1,100]:print(r)
for task in tasks:
    for r in read(next(M.glob('abla*/rine_selected_weights*'))):
        if r['task']==task and r['epoch']=='1':
            x=next(d for d in weights if d['task']==task and d['seed']==int(r['seed']) and d['epoch']==1)
            assert abs(x['max_layer_delta']-float(r['max_abs_mean_layer_delta_from_seeded_init']))<1e-6
# Fixed validation anchors. The intermediate steps are logit interpolations, not new guaranteed FPR budgets.
scan=[];tta=[];persistent=[]
for task in tasks:
    order=ids[task];y=np.array([lookup[i][0] for i in order])
    for snap in snaps:
        allhits=[]
        for seed in ['0','1','2']:
            S=np.stack([[raw[task,snap,seed,c][i] for i in order] for c in conds])
            t1,t5=[cuts[task,snap,seed,r] for r in rules[1:]]
            base=dict(task=task,model=snap,seed=seed)
            allhits.append(S>=t1)
            for a in np.arange(0,1.01,.05):
                t=(1-a)*t1+a*t5
                for c,s in zip(conds,S):scan.append(dict(**base,condition=c,alpha=round(a,2),**op(y,s>=t)))
            for method,s in [('original',S[0]),('mixed3_mean',S[[0,2,5]].mean(0)),('mixed3_median',np.median(S[[0,2,5]],axis=0)),('eight_mean',S.mean(0)),('eight_median',np.median(S,axis=0))]:
                auc,ap,rt,pr=roc(y,s)
                tta.append(dict(**base,method=method,auc=auc,ap=ap,tpr_low1=rt[10],tpr_low5=rt[50],**op(y,s>=t1)))
        total=np.array(allhits).sum((0,1))
        for i,n,v in zip(order,total,y):
            persistent.append(dict(task=task,model=snap,image_id=i,label=v,n_positive=n,n_views_seeds=24))
        print(task,snap,'miss24',sum((total==0)&(y==1)),'fp24',sum((total==24)&(y==0)))
save('persistent.csv',persistent);save('scan_detail.csv',scan);save('tta_detail.csv',tta)
for name,rs,k in [('scan',scan,'alpha'),('tta',tta,'method')]:
    q=avg(rs,['task','model',k],list(rs[0])[list(rs[0]).index(k)+1:],True);save(name+'.csv',q)
    for r in q:
        if r['model']=='epoch100' and (name=='tta' or r[k] in [.25,.5,.75]):print(r['task'],r[k],*[round(r[c]*100,2) for c in ['auc','tpr_low1','tpr_low5','tpr','fpr','acc'] if c in r])
