"""Run with NumPy from review_20261218. Inputs are the formal appendix evidence."""
from pathlib import Path
import numpy as np
import csv
D=Path(__file__).resolve().parent
P=D.parent.parent/'appendix'
M=P/'sdxl_M0-M4_20261218'
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
old=set((M/'old_hashes.txt').read_text().split())
images=rows(P/'cross_domain_v2_20261217/replay/indices/test.csv')+[
    x for x in rows(P/'unseen_generator_test_features_20261218/test_index.csv') if x['sha256'] not in old]
src=np.array([x['source'] for x in images])
assert len(src)==8459
real=['imdb','ffhq','celeba']
fake=['palette','stylegan3','flux1_dev','flux1_pro','sd15','stargan','vqgan','sdxl']
assert [sum(src==k) for k in real+fake]==[2000,500,1000,500,500,726,252,500,1000,1000,481]
def write(name,header,data):
    with (D/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(data)
scores={}
for n in (2,3,4):
    z=[]
    for seed in range(3):
        with np.load(M/'runs'/f'M{n}_{seed}.npz') as a:
            v=a['val'][2]
            m=np.median(v)
            c=a['cut'][2]
            assert c>m
            s=(a['test'][2]-m)/(c-m)
            assert np.array_equal(s>=1,a['test'][2]>=c)
            z.append(s)
    scores[n]=np.array(z)
scores['OR']=np.maximum(scores[2],scores[3])
over=[]
summary=rows(D/'M2_M3.csv')
for i,view in enumerate('OU'):
    for k in real+fake:
        a,b=[scores[n][:,i,src==k]>=1 for n in (2,3)]
        counts=np.array([np.sum(x,axis=1) for x in (a&b,a&~b,b&~a,~a&~b)]).T
        assert np.all(counts.sum(1)==a.shape[1])
        for j,ct in enumerate(counts):
            over.append([view,k,j,a.shape[1],*ct,*(100*ct/a.shape[1])])
        avg=100*counts.mean(0)/a.shape[1]
        ref=next(r for r in summary if (r['view'],r['method'],r['threshold'])==(view,'OR','fixed'))
        assert abs(100-avg[3]-float(ref[k]))<.0001
        over.append([view,k,'mean',a.shape[1],*(['']*4),*avg])
        print(view,k,avg.round(2))
write('overlap.csv','view source seed n both only2 only3 neither both_pct only2_pct only3_pct neither_pct',over)
# Row zero is the observed sample. All seeds, views and models share each resample.
rng=np.random.default_rng(20261218)
B=5000
W={}
for k in ['celeba']+fake[:4]:
    size=int(sum(src==k))
    W[k]=np.vstack([np.ones((1,size),dtype=np.int16),rng.multinomial(size,np.full(size,1/size),B).astype(np.int16)])
def auc(s,k):
    # Weighted Mann-Whitney statistic, half credit for tied scores.
    r=s[src=='celeba']
    y=s[src==k]
    order=r.argsort()
    l=np.searchsorted(r[order],y)
    h=np.searchsorted(r[order],y,'right')
    out=[]
    for j in range(0,B+1,250):
        sl=slice(j,j+250)
        c=np.cumsum(W['celeba'][sl][:,order],axis=1,dtype=np.int32)
        c=np.pad(c,((0,0),(1,0)))
        out.append(((c[:,l]+c[:,h])*W[k][sl]).sum(1)/(2*len(r)*len(y)))
    return np.concatenate(out)
results=[]
def record(view,name,x):
    mean=100*x.mean(0)
    results.append([view,name,*(100*x[:,0]),mean[0],*np.percentile(mean[1:],[2.5,97.5])])
    print(view,name,np.round(results[-1][2:],3))
def rate(t,k):
    return (t[:,src==k].astype(np.int32)@W[k].T)/W[k].shape[1]
for i,view in enumerate('OU'):
    pred={n:s[:,i]>=1 for n,s in scores.items()}
    A={n:np.mean([[auc(s,k) for s in scores[n][:,i]] for k in fake[2:4]],axis=0) for n in (2,3,4)}
    for n in (2,3,4):
        ref=[float(r['auc']) for r in rows(M/'runs/results.csv') if r['model']==f'M{n}' and r['view']==view and r['head']=='fusion' and r['real']=='celeba' and r['fake'] in fake[2:4]]
        np.testing.assert_allclose(A[n][:,0].mean(),np.mean(ref),atol=1e-9)
        record(view,f'M{n}_FLUX_AUC',A[n])
    record(view,'M4-M2_FLUX_AUC',A[4]-A[2])
    for n,m in [(4,2),('OR',2),('OR',3)]:
        record(view,f'{n}-{m}_FPR',rate(pred[n],'celeba')-rate(pred[m],'celeba'))
        if n=='OR':
            record(view,f'OR-{m}_macro4_TPR',np.mean([rate(pred[n],k)-rate(pred[m],k) for k in fake[:4]],axis=0))
    for k in fake[:4]:
        record(view,'OR_TPR_'+k,rate(pred['OR'],k))
# Post-hoc diagnostic only. Refit the empirical 10% ceiling in each resample.
for k in real[:2]:
    size=int(sum(src==k))
    W[k]=np.vstack([np.ones((1,size),dtype=np.int16),rng.multinomial(size,np.full(size,1/size),B).astype(np.int16)])
def budget(s):
    cuts=[]
    for k in real:
        v=s[src==k]
        o=v.argsort()[::-1]
        j=(np.cumsum(W[k][:,o],axis=1,dtype=np.int32)>len(v)//10).argmax(1)
        cuts.append(v[o[j]])
    threshold=np.max(cuts,axis=0)
    return np.mean([(W[k]*(s[src==k][None,:]>threshold[:,None])).sum(1)/W[k].shape[1] for k in fake[:4]],axis=0)
for i,view in enumerate('OU'):
    diag={n:np.array([budget(s) for s in scores[n][:,i]]) for n in (2,3,'OR')}
    for n,x in diag.items():
        ref=next(r for r in summary if (r['view'],r['method'],r['threshold'])==(view,str(n) if n=='OR' else 'M'+str(n),'diag10'))
        assert abs(x[:,0].mean()*100-float(ref['macro4']))<.0001
    for n in (2,3):
        record(view,f'OR-{n}_diag10_macro4',diag['OR']-diag[n])
    if i==0:
        orig=diag['OR']-diag[3]
record('U-O','OR-3_diag10_change',diag['OR']-diag[3]-orig)
write('bootstrap.csv','view metric seed0 seed1 seed2 estimate low95 high95',results)

