"""Re-evaluate stored logits, including a zero cutoff, without fitting on test labels."""
import os,sys,csv,io,zipfile,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score,average_precision_score
from collections import defaultdict
root=Path(os.getenv('DDA_WORKSPACE','.')).resolve()
out=root/'output/final_evidence_20261216'
data=root/'tmp/ablation_rerun'
archive=root/'tmp/multilayer_review_20261203'
linear=root/'DDA4220-AI-Face-Detection-Project/results/basic_linear_mlp/final_six_20261202'
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(file,rows):
    with (out/file).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def metrics(y,s,cut):
    fp,tp,_=roc_curve(y,s,drop_intermediate=False)
    a=(s>=cut)
    hit=int(a[y==1].sum());bad=int(a[y==0].sum())
    assert sum(y)==1000 and len(y)==3000
    return dict(n_real=2000,n_fake=1000,tp=hit,fp=bad,fn=1000-hit,tn=2000-bad,tpr=hit/1000,fpr=bad/2000,
        acc=(hit+2000-bad)/3000,roc_auc=roc_auc_score(y,s),ap=average_precision_score(y,s),balanced_accuracy=(hit/1000+1-bad/2000)/2,
        f1=2*hit/(hit+bad+1000),TPR_at_test_FPR1=tp[fp<=0.01].max())
def main():
    vals=read(data/'archived_validation_thresholds_1211.csv')
    test=read(data/'data/test.csv')
    outrows=[]
    for t,target,g in [('stargan','vqgan',7),('vqgan','stargan',11)]:
        expected={r['sha256']:int(r['Target']) for r in test if r['Target']=='0' or r['source'].lower().endswith(target)}
        assert len(expected)==3000
        for m in ['linear','multi_mlp','rine']:
            for k in range(3):
                loc=f'runs/{t}/{m}/mixed3/seed{k}/evaluation/predictions.csv'
                if m=='linear':raw=(linear/loc).read_bytes()
                else:
                    with zipfile.ZipFile(archive/f'group-{g+(m=="rine"):02d}-{t}-{m}.zip') as z:raw=z.read(loc)
                rules={r['rule']:r for r in vals if (r['head'],r['task'],r['seed'])==(m,t,str(k))}
                epoch=rules['original']['best_epoch']
                cuts={n:float(r['threshold']) for n,r in rules.items()}
                if m=='rine':cuts['default_zero']=0.
                else:cuts={'validation_real_fpr_1pct':cuts['validation_real_fpr_1pct']}
                groups=defaultdict(list)
                for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
                    assert r['task']==t and r['test_source']==target and r['seed']==str(k) and r['model']==m
                    groups[r['condition']].append((r['image_id'],int(r['y_true']),float(r['logit_fake'])))
                assert len(groups)==8
                for cond,points in groups.items():
                    assert len(points)==3000 and {h:y for h,y,v in points}==expected
                    y=np.array([label for h,label,v in points]);s=np.array([v for h,label,v in points])
                    for rule,th in cuts.items():
                        outrows.append(dict(train=t,test=target,model=m,epoch=epoch,seed=k,condition=cond,rule=rule,threshold=th,**metrics(y,s,th)))
            print(t,m,len(outrows),flush=True)
    assert len(outrows)==336
    save('archived_replay.csv',outrows)
    for t in ['stargan','vqgan']:
        for rule in cuts:
            group=[r for r in outrows if r['train']==t and r['model']=='rine' and r['rule']==rule]
            print(t,rule,len(group),[round(np.mean([r[k] for r in group])*100,3) for k in ('acc','tpr','fpr','f1','balanced_accuracy','TPR_at_test_FPR1')])
if __name__=='__main__':main()
