"""Replay full E6 checkpoints and fixed source calibration; no target tuning."""
import csv, gzip, json, hashlib, sys
from collections import defaultdict
import numpy as np
import torch
from cpu_features import B,O,W,read,save,extract,sha
from expand import extra
torch.set_num_threads(3)
D=B/'01_组员补件'/'01_E6_weights_validation'
H=next((B/'roc_pr_handoff_20261213').rglob('single19_unit18_unseen_scores.csv.gz'))
def groups(rows,fields):
    result=defaultdict(list)
    for r in rows: result[tuple(r[k] for k in fields.split())].append(r)
    return result
def summarize(rows,fields,metrics):
    result=[]
    for key,rs in groups(rows,fields).items():
        row=dict(zip(fields.split(),key))
        assert len(rs)==3
        for k in metrics.split():
            x=[r[k] for r in rs]
            row[k]=np.mean(x); row[k+'_sd']=np.std(x,ddof=1)
        result.append(row)
    return result
def evaluate(real,fake,cut):
    rr=np.sort(real)
    left=np.searchsorted(rr,fake);right=np.searchsorted(rr,fake,side='right')
    auc=np.mean((left+right)*.5/len(rr))
    fp=int(np.sum(real>=cut));tp=int(np.sum(fake>=cut))
    fpr=fp/len(real);tpr=tp/len(fake)
    return dict(auc=auc,tpr=tpr,fpr=fpr,tnr=1-fpr,fnr=1-tpr,ba=(1+tpr-fpr)/2,
                acc=(tp+len(real)-fp)/(len(real)+len(fake)),fp=fp,tp=tp,fn=len(fake)-tp,tn=len(real)-fp)
def vec(rows,col):return np.array([float(r[col]) for r in rows])
def rates(x,cut):return np.mean(x>=cut)
def budget(x,n):return np.nextafter(np.sort(x,axis=1)[:,-n-1].max(),np.inf)
def main(full):
    val=read(D/'validation_logits.csv')
    assert len(val)==27000
    meta={r['sha256']:(r['Target'],r['source']) for r in read(B/'data/val.csv')}
    train={r['sha256'] for r in read(B/'data/train.csv')}
    test={r['sha256']:r['Target'] for r in read(B/'data/test.csv')}
    assert not (set(meta)&set(test) or train&set(test) or train&set(meta))
    ref={(r['task'],r['seed'],r['rule']):float(r['threshold']) for r in read(D/'thresholds.csv')}
    assert len(ref)==18
    for r in read(O/'operating.csv'):
        if r['model']=='epoch100':assert ref[r['task'],r['seed'],r['rule']]==float(r['cut'])
    with gzip.open(H,'rt') as f:
        held=groups((r for r in csv.DictReader(f) if r['snapshot']=='epoch100'),'task seed condition')
    assert len(held)==48
    assert all(len(rs)==3000 and len({r['image_id'] for r in rs})==3000 and all(test[r['image_id']]==r['y_true'] for r in rs) for rs in held.values())
    items=[(r['source'],r['image_id'],None) for r in read(O/'small_ids.csv')]
    assert len(items)==872
    if full:items+=extra()
    for i in range(0,len(items),8):
        from cpu_features import rank
        assert (O/'pilot_cache'/(rank(''.join(h for a,h,path in items[i:i+8]))+'.npz')).exists()
    x,_=extract(items)
    x=18*torch.nn.functional.normalize(x[:,18,:],dim=1)
    name=np.array([a for a,h,path in items])
    records=[];audit=[];cal=[];external=[];sweep=[];scores=[]
    backbone=sha(W)
    for (task,seed),vs in groups(val,'task seed').items():
        ck=D/f'runs/{task}/single19/unit18/seed{seed}/epoch100.pt'
        c=torch.load(ck,map_location='cpu',weights_only=True)
        assert (c['task'],str(c['seed']),c['representation'],c['normalization'],c['backbone_sha256'])==(task,seed,'single19','unit18',backbone)
        assert len(set(c['train_hashes']))==3000 and set(c['train_hashes'])<=train
        assert len(set(c['val_hashes']))==1500
        assert all(meta[r['image_id']]==(r['y_true'],r['source']) and r['epoch']=='100' for r in vs)
        by=groups(vs,'condition')
        assert set(by)=={('original',),('jpeg80',),('resize50',)}
        reals=[]
        for rows in by.values():
            assert len(rows)==1500 and {r['image_id'] for r in rows}==set(c['val_hashes'])
            reals.append(vec(sorted([r for r in rows if r['y_true']=='0'],key=lambda r:r['image_id']),'logit_fake'))
        a=np.array(reals);assert a.shape==(3,1000) and np.isfinite(a).all()
        net=torch.nn.Sequential(torch.nn.Linear(1024,256),torch.nn.ReLU(),torch.nn.Linear(256,1))
        net.load_state_dict(c['state']);net.eval()
        with torch.no_grad():s=net(x).flatten().numpy().astype(float)
        tag=dict(task=task,seed=seed)
        orig={r['image_id']:float(r['score']) for r in held[task,seed,'original']}
        orig.update({r['image_id']:float(r['logit_fake']) for r in by['original',]})
        pairs=[(s[j],orig[h]) for j,(n,h,path) in enumerate(items) if h in orig]
        new,old=np.array(pairs).T
        assert len(new)==328 and np.corrcoef(new,old)[0,1]>.999
        primary=ref[task,seed,'validation_real_fpr_1pct']
        audit.append(dict(**tag,sha256=sha(ck),backbone=backbone,n=len(old),corr=np.corrcoef(new,old)[0,1],
                          max_abs=np.max(abs(new-old)),flips=int(np.sum((new>=primary)!=(old>=primary)))))
        for j,(src,h,path) in enumerate(items):
            if src in ['sd','palette','commercial','real']:
                scores.append(dict(**tag,source=src,image_id=h,logit=s[j],cut=primary,pilot=int(j<256)))
        for n in [0,5,10,20,30,50]:
            cut=budget(a,n)
            if n in [10,50]:
                supplied=ref[task,seed,f'validation_real_fpr_{n//10}pct']
                assert np.array_equal(a>=cut,a>=supplied),(cut,supplied)
                cut=supplied
            for (view,),rs in by.items():
                cal.append(dict(**tag,budget=n/1000,condition=view,cut=cut,**evaluate(*[vec([r for r in rs if r['y_true']==k],'logit_fake') for k in '01'],cut)))
            for (t,z,view),rs in held.items():
                if (t,z)!=(task,seed):continue
                values=[vec([r for r in rs if r['y_true']==k],'score') for k in '01']
                assert list(map(len,values))==[2000,1000]
                records.append(dict(**tag,budget=n/1000,condition=view,cut=cut,**evaluate(*values,cut)))
            real=np.array([v for h,v in orig.items() if test.get(h)=='0'])
            assert len(real)==2000
            for source in ['sd','palette','commercial']:
                for part,mask in [('pilot',np.arange(len(s))<256),('extra',np.arange(len(s))>=872),('all',np.ones(len(s),bool))]:
                    fake=s[(name==source)&mask]
                    if len(fake)==0:continue
                    external.append(dict(**tag,budget=n/1000,source=source,part=part,n=len(fake),cut=cut,**evaluate(real,fake,cut)))
        print(audit[-1],flush=True)
    assert len(audit)==6
    for key,rs in groups(records,'task seed budget').items():
        assert len(rs)==8
        sweep.append(dict(zip(['task','seed','budget'],key),**{k:np.mean([r[k] for r in rs]) for k in ['tpr','fpr','ba','acc']},worst_fpr=max(r['fpr'] for r in rs),worst_tpr=min(r['tpr'] for r in rs)))
    prefix='e6_' if full else 'preview_'
    for key,rs in [('audit',audit),('scores',scores),('validation',cal),('conditions',records),('external',external),
                   ('budgets',summarize(sweep,'task budget','tpr fpr ba acc worst_fpr worst_tpr')),
                   ('summary',summarize(external,'task budget source part n','auc tpr fpr ba acc'))]:
        save(prefix+key+'.csv',rs)
if __name__=='__main__':main('--full' in sys.argv)
