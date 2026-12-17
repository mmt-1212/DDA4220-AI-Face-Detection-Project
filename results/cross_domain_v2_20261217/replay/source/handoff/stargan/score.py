"""Run the locked O/U comparisons once, sharing real and fake scores across pairings."""
from fit import *
import gzip
OLD=ROOT/'output/resolution_codec_matched_20261216'
BASELINE=ROOT/'output/random_degradation_D0_D5_20261216'
HEADS=(*BRANCHES,'fusion')
def sd_or_palette(rr):
    p=ROOT/'tmp/resolution_codec_matched_20261216/native_external_original.npz'
    with np.load(p,allow_pickle=False) as f:
        hs=f['sha256'].tolist();ii={h:i for i,h in enumerate(hs)}
        assert hs==[r['sha256'] for r in read(OLD/'manifest.csv') if r['split']=='test'][4000:5669]
        x=f['features'][[ii[h] for h in hashes(rr)]]
    assert x.shape==(500,1792)
    return pair(x)
def stack(*xs):return tuple(np.vstack(y) for y in zip(*xs,strict=True))
def all_logits(heads,x,record):
    raw=logits(heads,x)
    m=[float(record[k]) for k in ('median_final','median_layer19')]
    s=[float(record[k]) for k in ('iqr_final','iqr_layer19')]
    out=np.vstack((raw,fuse(raw,m,s)))
    assert np.isfinite(out).all()
    return out
def calc(real,fake,threshold):
    n,m=len(real),len(fake)
    fp=int((real>=threshold).sum());tp=int((fake>=threshold).sum())
    r=np.sort(real)
    auc=(np.searchsorted(r,fake,'left')+np.searchsorted(r,fake,'right')).sum()/(2*n*m)
    return dict(n_real=n,n_fake=m,FP=fp,TP=tp,TN=n-fp,FN=m-tp,FPR=fp/n,TPR=tp/m,AUC=auc,
                balanced_accuracy=.5*(1-fp/n+tp/m),accuracy=(n-fp+tp)/(n+m))
def calibration(f):
    return {(r['experiment'],int(r['seed']),r['head']):r for r in read(f)}
def native(t):
    return stack(existing('test','original',t['imdb']+t['vqgan']),sd_or_palette(t['sd15']))
def replay(t,x):
    waitfor(TEMP/'E0_calibration.csv')
    cal=calibration(TEMP/'E0_calibration.csv')
    ref={(int(r['seed']),r['model'],r['source']):r for r in read(OLD/'metrics_by_seed.csv') if r['arm']=='E0' and r['train']==TASK and r['real_pool']=='main_real' and r['source'] in ['vqgan','sd']}
    diff=[];frames={};rr=t['other'][:3500]
    with np.load(BASELINE/'scores/original.npz',allow_pickle=False) as f:
        old={k:i for i,k in enumerate(f[TASK].tolist())};indices=[old[h] for h in hashes(rr)]
        for seed in SEEDS:
            score=all_logits(load_models('E0',seed),x,cal['E0',seed,'fusion'])
            previous=f[f'stargan_{seed}_D0'][:,indices]
            frames[f'E0_{seed}']=score
            for b,z,prev in zip(HEADS,score,previous):
                cut=float(cal['E0',seed,b]['threshold'])
                for src,idx in [('vqgan',slice(2000,3000)),('sd',slice(3000,3500))]:
                    d=ref[seed,b,src]
                    rec=calc(z[:2000],z[idx],cut)
                    row=dict(seed=seed,head=b,fake_source=src,TP_delta=rec['TP']-int(d['tp']),FP_delta=rec['FP']-int(d['fp']),
                         AUC_abs_delta=abs(rec['AUC']-float(d['roc_auc'])),threshold_abs_delta=abs(cut-float(d['threshold'])),
                         n_scores_compared=3500,max_logit_abs_delta=float(np.max(np.abs(z-prev))),decisions_changed=int(np.sum((z>=cut)!=(prev>=cut))))
                    diff.append(row)
    assert len(diff)==18
    assert all(r['TP_delta']==r['FP_delta']==r['decisions_changed']==0 and r['AUC_abs_delta']<.0001 and r['threshold_abs_delta']<1e-8 for r in diff),diff[:2]
    save(HERE/'E0_replay.csv',diff)
    print('E0 checked on IMDB, VQGAN and SD1.5 across all seeds and heads',flush=True)
    return frames
def emit(folder,cal,records,frames,reals,fakes,real_lookup=None):
    folder.mkdir(parents=True,exist_ok=True)
    metrics=[];n=0
    path=folder/'scores.csv.gz'
    with gzip.open(path.with_suffix('.tmp'),'wt',encoding='utf-8',newline='',compresslevel=5) as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['direction','experiment','seed','head','view','image_id','source','label','score','threshold','prediction'])
        ss=np.array([r['source'] for r in records])
        ids=[(r['image_id'],r['source'],r['label']) for r in records]
        for view,a,seed in product(['O','U'],ARMS,SEEDS):
            score=frames[view,a,seed]
            assert score.shape==(3,len(records)) and np.isfinite(score).all()
            for j,b in enumerate(HEADS):
                z=score[j];cut=float(cal[a,seed,b]['threshold'])
                pred=(z>=cut).astype(np.uint8)
                out.writerows((TASK,a,seed,b,view,*row,float(s),cut,int(y)) for row,s,y in zip(ids,z,pred))
                n+=len(ids)
                for real,fake in product(reals,fakes):
                    real_scores=z[ss==real] if real_lookup is None else real_lookup[view,a,seed,b,real]
                    metrics.append(dict(direction=TASK,experiment=a,seed=seed,head=b,view=view,real_source=real,fake_source=fake,
                                   threshold=cut,**calc(real_scores,z[ss==fake],cut)))
    path.with_suffix('.tmp').replace(path)
    save(folder/'metrics.csv',metrics)
    print(folder.name,n,'scores',len(metrics),'metrics',flush=True)
    return metrics
def check_lock():
    lock=json.loads((HERE/'lock.json').read_text())
    assert digest(HERE/'calibration.csv')==lock['calibration'] and digest(HERE/'heads.csv')==lock['weights']
    for group in ('scripts','checkpoint_hashes'):
        for k,h in lock[group].items():assert digest(HERE/k)==h,k
    return lock
def main():
    t=gather()
    x=native(t)
    old=replay(t,x)
    waitfor(HERE/'lock.json')
    lock=check_lock();cal=calibration(HERE/'calibration.csv')
    assert len(cal)==36
    non={'O':stack(x,pair(get(t,'ffhq','O','original'))),'U':pair(get(t,'other','U','original'))}
    frames={}
    models={(a,s):load_models(a,s) for a,s in product(ARMS,SEEDS)}
    for v,a,s in product(['O','U'],ARMS,SEEDS):
        inputs=non[v]
        if a=='E0' and v=='O':
            frames[v,a,s]=np.hstack([old[f'E0_{s}'],all_logits(models[a,s],tuple(q[3500:] for q in inputs),cal[a,s,'fusion'])])
        else:frames[v,a,s]=all_logits(models[a,s],inputs,cal[a,s,'fusion'])
    print('Non-CelebA predictions prepared. All settings locked.',flush=True)
    for view in ('O','U'):
        ce=pair(get(t,'celeba',view,'original'))
        check_lock()
        for a,seed in product(ARMS,SEEDS):
            f=TEMP/f'locked_{view}_{a}_{seed}.npz'
            sig=sha((digest(HERE/'lock.json')+view+a+str(seed)+orderhash(t['celeba'])).encode())
            if not f.exists():
                atom(f,signature=sig,z=all_logits(models[a,seed],ce,cal[a,seed,'fusion']))
            with np.load(f,allow_pickle=False) as r:
                assert r['signature'].item()==sig
                frames[view,a,seed]=np.hstack([frames[view,a,seed],r['z']])
    save(HERE/'test_order.csv',[{k:r[k] for k in ['image_id','sha256','source','label','group_id','identity_status']} for r in t['tests']])
    records=emit(HERE,cal,t['tests'],frames,REALS,FAKES)
    assert len(records)==432
    js(HERE/'evaluation.json',dict(finished_utc=now(),locked_utc=lock['locked_utc'],unique_test_images=5000,
        calibration_sha256=digest(HERE/'calibration.csv'),scores_sha256=digest(HERE/'scores.csv.gz'),metrics_sha256=digest(HERE/'metrics.csv')))
if __name__=='__main__':main()

