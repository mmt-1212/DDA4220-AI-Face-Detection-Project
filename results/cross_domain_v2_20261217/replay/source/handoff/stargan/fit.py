"""Paired mixed3 fits and raw-view calibration, no test-driven model choices."""
from core import *
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def state_hash(net):
    return sha(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values()))
def existing(split,cond,rr):
    src=common.read_rows(W/'data',split)
    ix=[int(r['original_position']) for r in rr]
    assert hashes(rr)==[src[i]['sha256'] for i in ix]
    f=common.load_features(W/'cache',W/'data',split,cond)[ix].astype(np.float32)
    l=normalize(common.load_features(W/'cache',W/'data',split,cond,True)[ix,18,:])
    return f,l
def logits(net,x):
    return np.stack([scores_for(m,u) for m,u in zip(net,x,strict=True)])
def checkpoint(a,seed,h):return CK/f'{a}_{h}_seed{seed}_epoch100.pt'
def load_models(a,seed):
    heads=[]
    for b,n in zip(BRANCHES,(768,1024)):
        ck=torch.load(checkpoint(a,seed,b),map_location='cpu',weights_only=True)
        assert [ck['meta'][j] for j in ['experiment','seed','head']]==[a,seed,b]
        h=build_head('mlp',n);h.load_state_dict(ck['state']);heads.append(h.eval())
    return heads
def fuse(raw,med,iqr):return .5*((raw[0]-med[0])/iqr[0]+(raw[1]-med[1])/iqr[1])
def calibrate(a,seed,x):
    q,med,p=np.percentile(x,[25,50,75],axis=(1,2));iqr=p-q
    assert x.shape==(2,3,1000) and np.all(iqr>0)
    rows=[]
    for i,(b,z) in enumerate(zip((*BRANCHES,'fusion'),(x[0],x[1],fuse(x,med,iqr)))):
        cut=target_threshold(dict(zip(VIEWS,z)),1)
        fp=(z>=cut).sum(1)
        assert max(fp)<=10
        r=dict(direction=TASK,experiment=a,seed=seed,head=b,threshold=cut,calibration_view='O',
            median=med[i] if i<2 else '',iqr=iqr[i] if i<2 else '',median_final=med[0],median_layer19=med[1],iqr_final=iqr[0],iqr_layer19=iqr[1],
            validation_n_per_view=1000,validation_fpr=max(fp)/1000,**{v+'_fp':n for v,n in zip(VIEWS,fp)},**{v+'_fpr':n/1000 for v,n in zip(VIEWS,fp)})
        if a=='E0':
            old=next(row for row in read(ROOT/'output/resolution_codec_matched_20261216/calibration.csv') if row['arm']=='E0' and row['train']==TASK and row['model']==b and int(row['seed'])==seed)
            np.testing.assert_allclose([*med,*iqr,cut],[float(old[c]) for c in ['median_f','median_l','iqr_f','iqr_l','threshold']],atol=1e-8,rtol=0)
        rows.append(r)
    return rows
def fit():
    t=gather();assert len(read(HERE/'probe_replay.csv'))==4
    y=torch.tensor([float(r['label']) for r in t['base']],dtype=torch.float32)
    assert all([float(r['label']) for r in t[a]]==y.tolist() for a in ARMS)
    positions={r['original_position']:i for i,r in enumerate(t['base'])}
    ix=[positions[r['original_position']] for r in t['add']]
    assert len(ix)==750 and len(set(ix))==750 and not y[ix].any()
    assert all(t['base'][i]['role']=='imdb_replace' for i in ix)
    save(HERE/'training_order.csv',[dict(position=i,original_position=r['original_position'],label=r['label'],E0_E1=r['sha256'],E2_E3=t['E2'][i]['sha256']) for i,r in enumerate(t['base'])])
    val=[existing('val',v,t['cal']) for v in VIEWS]
    logs=[];cals=[];vals={'sha256':np.array(hashes(t['cal']))}
    arch=[r for r in read(ROOT/'output/final_evidence_20261216/training_heads.csv') if r['train']==TASK and r['arm']=='mixed3']
    assert len(arch)==6
    save(HERE/'E0_archived_heads.csv',arch)
    banks={}
    def data_for(a):
        if a in banks:return banks[a]
        print('Preparing training views for',a,flush=True)
        out=[]
        for c in VIEWS:
            if a=='E1':x=pair(get(t,'base','U',c))
            else:
                if a=='E2':x=existing('train',c,t['base'])
                else:x=tuple(y.copy() for y in banks['E1'][c])
                ynew=pair(get(t,'add','O' if a=='E2' else 'U',c))
                for u,z in zip(x,ynew):u[ix]=z
            out.append(x)
        banks[a]=dict(zip(VIEWS,out))
        return banks[a]
    # Verify E0 before the paired seed-0 run. Remaining fits follow the same locked settings.
    seq=[('E0',s) for s in SEEDS]+[(a,s) for s in SEEDS for a in ['E2','E1','E3']]
    for a,seed in seq:
        bank=None if a=='E0' else data_for(a)
        for i,b in enumerate(BRANCHES):
            old=next(r for r in arch if r['branch']==b and int(r['seed'])==seed)
            assert int(old['epoch'])==100 and old['ordered_train_sha256']==orderhash(t['base'])
            if bank is not None:
                feats={v:torch.from_numpy(bank[v][i]) for v in VIEWS}
                bankhash=sha(''.join(sha(bank[v][i].tobytes()) for v in VIEWS).encode())
            else:bankhash='archived_mixed3'
            meta=dict(direction=TASK,experiment=a,seed=seed,head=b,epochs=100,augmentation='mixed3',
                      train_sha256=orderhash(t[a]),bank_sha256=bankhash,training_base='U' if a in ('E1','E3') else 'O',
                      n_imdb=1500 if a in ('E0','E1') else 750,n_ffhq=0 if a in ('E0','E1') else 750,n_stargan=1500,
                      status='reused' if a=='E0' else 'new')
            f=checkpoint(a,seed,b)
            if not f.exists():
                h=read_head(TASK,b,seed) if a=='E0' else fit_head(feats,y,seed,'mixed3')
                temp=f.with_suffix('.part');torch.save(dict(meta=meta,state=h.state_dict()),temp);temp.replace(f)
            ck=torch.load(f,map_location='cpu',weights_only=True)
            assert ck['meta']==meta
            h=build_head('mlp',[768,1024][i]);h.load_state_dict(ck['state'])
            hsh=state_hash(h)
            if a=='E0':assert hsh==old['model_sha256']
            logs.append(dict(**meta,sha256=hsh,checkpoint='checkpoints/'+f.name,file_sha256=digest(f)))
            save(HERE/'heads.csv',logs)
            print(meta['status'],f.name,flush=True)
        heads=load_models(a,seed)
        x=np.stack([logits(heads,v) for v in val],axis=1)
        vals[f'{a}_{seed}']=x
        cals.extend(calibrate(a,seed,x))
        save(TEMP/'calibration_progress.csv',cals)
        if a=='E0' and seed==2:save(TEMP/'E0_calibration.csv',cals)
        if a=='E3' and seed==0:print('All four seed-0 settings passed calibration',flush=True)
    assert len(logs)==len({r['sha256'] for r in logs})==24 and len(cals)==36
    save(HERE/'calibration.csv',cals);atom(HERE/'validation_scores.npz',**vals)
    print('All heads fitted and calibrated',flush=True)
    waitfor(HERE/'score.py');waitfor(HERE/'E0_replay.csv')
    lock=dict(locked_utc=now(),manifest=digest(DATA/'shared_manifest.csv'),calibration=digest(HERE/'calibration.csv'),
        weights=digest(HERE/'heads.csv'),checkpoint_hashes={r['checkpoint']:r['file_sha256'] for r in logs},
        scripts={k:digest(HERE/k) for k in ('core.py','fit.py','extract.py','score.py')},
        direction=TASK,seeds=SEEDS,experiments=ARMS,views=['O','U'],heads=[*BRANCHES,'fusion'],real_sources=REALS,fake_sources=FAKES,
        primary_real='celeba',primary_view='O',score_rule='score >= fixed threshold from O validation real per head, seed and experiment',
        planned_contrasts=['E1-E0','E3-E2','E2-E0','E3-E1','(E3-E2)-(E1-E0)'],selection='No adjustment after viewing the test labels or outcomes')
    if not (HERE/'lock.json').exists():js(HERE/'lock.json',lock)
    else:assert json.loads((HERE/'lock.json').read_text())['weights']==lock['weights']
    print('Lock ready for final evaluation',flush=True)
if __name__=='__main__':fit()

