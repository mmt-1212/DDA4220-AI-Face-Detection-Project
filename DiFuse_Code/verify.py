"""Check saved DiFuse predictions and report metrics on CPU."""
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results'
VIEWS = ['original','jpeg80','resize50']
TEST = ['original','jpeg90','jpeg80','jpeg70','jpeg60','resize50','webp80','resize50_jpeg70']
NAMES = {'STARGAN':'StarGAN','taming_transformer_VQGAN':'VQGAN','sd':'SD1.5','palette':'Palette'}
torch.set_num_threads(2)


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def heads(train, seed):
    for name, dim in [('final',768), ('block19',1024)]:
        path = ROOT/'weights'/train/f'seed{seed}'/f'{name}.pt'
        cp = torch.load(path, map_location='cpu', weights_only=True)
        model = torch.nn.Sequential(torch.nn.Linear(dim,256),torch.nn.ReLU(),torch.nn.Linear(256,1))
        model.load_state_dict(cp['state'])
        yield model.eval()


@torch.no_grad()
def predict(models, final, block19):
    x = (final, 18*block19/np.linalg.norm(block19, axis=1, keepdims=True))
    return np.stack([m(torch.from_numpy(a)).numpy().ravel() for m,a in zip(models,x)])


def scale(z, median, iqr):
    return ((z.astype(float)-median[:,None])/iqr[:,None]).mean(0)


def metrics(real, fake, threshold):
    y = np.r_[np.zeros(len(real)),np.ones(len(fake))]
    z = np.r_[real,fake]
    fp,tp,_ = roc_curve(y,z,drop_intermediate=False)
    return np.array([roc_auc_score(y,z),np.mean((z>=threshold)==y),
                     np.mean(fake>=threshold),np.mean(real>=threshold),tp[fp<=.01].max()])*100


def run():
    np.set_printoptions(suppress=True)
    params = json.loads((DATA/'calibration.json').read_text())
    val,test,ex = [dict(np.load(DATA/f'{name}.npz')) for name in
                   ['val_logits','test_logits','example_features']]
    original = rows(DATA/'01_main/fusion_metrics.csv')
    checks = {(r['train'],int(r['seed']),r['condition'],r['source'],r['model']):r for r in original}
    stats = defaultdict(list)
    details = []
    for setting,train,target in [('A','stargan','taming_transformer_VQGAN'),('B','vqgan','STARGAN')]:
        for seed in range(3):
            key = f'{train}_{seed}'
            logits = predict(heads(train,seed),ex['final'],ex['block19'])
            np.testing.assert_allclose(logits,test['original_'+key][:,ex['indices']],atol=1e-4,rtol=1e-4)
            v = np.stack([val[c+'_'+key][:,val[c+'_source']=='real'] for c in VIEWS],axis=1).astype(float)
            assert v.shape==(2,3,1000)
            lo,med,hi = np.percentile(v,[25,50,75],axis=(1,2))
            q = hi-lo
            saved = params[key]
            np.testing.assert_allclose([med,q],[saved['median'],saved['iqr']])
            fused = ((v-med[:,None,None])/q[:,None,None]).mean(0)
            vv = np.concatenate([v,fused[None]])
            cut = np.nextafter(np.sort(vv,axis=2)[:,:,-11].max(1),np.inf)
            np.testing.assert_allclose(cut[2],saved['threshold'])
            assert ((fused>=cut[2]).sum(1)<=10).all()
            for c in TEST:
                groups,z = test[c+'_source'],test[c+'_'+key]
                for src in [target]+(['sd','palette'] if c=='original' else []):
                    for j,score in enumerate([z[0].astype(float),z[1].astype(float),scale(z,med,q)]):
                        model = ['final_raw','layer19','fusion'][j]
                        a,b = score[groups=='real'],score[groups==src]
                        result = metrics(a,b,cut[j])
                        r = checks[train,seed,c,src,model]
                        np.testing.assert_allclose(result[[0,2,3]], [100*float(r[k]) for k in ('auc','tpr','fpr')],atol=.01)
                        details.append([setting,seed,c,NAMES[src],model,*result])
                        if c=='original' and src in [target,'palette']:
                            stats['Table 4 / '+model].append(result)
                        if j==2:
                            if src==target:
                                stats['Table 5 / 1%'].append(result)
                                stats['A7 / '+setting+' / '+c].append(result)
                            if c=='original':
                                stats['A3 / '+setting+' / '+NAMES[src]].append(result)
    assert len(details)==180
    print('12 heads checked on 50 example inputs. Matched', len(details),'archived metric rows.')
    print('AUC, ACC, TPR, FPR, R1 (%)')
    for key,values in sorted(stats.items()):
        print(key, np.mean(values,axis=0).round(3))
    peer = rows(DATA/'01_main/peer/peer_metrics.csv')
    report = rows(DATA/'report_tables/Table_3.csv')[-1]
    for setting, train, internal in [('A','stargan','VQGAN'),('B','vqgan','StarGAN')]:
        # Combine internal predictions with per-seed metrics from external tests.
        parts = [np.mean(stats['A3 / '+setting+' / '+internal],0)[:4]]
        for src in ['sd','palette','stylegan3']:
            subset = [r for r in peer if r['model']=='fusion' and r['train']==train
                      and r['real_pool']=='main_real' and r['condition']=='original' and r['source']==src]
            assert len(subset)==3
            parts.append(np.mean([[100*float(r[k]) for k in ['roc_auc','acc','tpr','fpr']] for r in subset],0))
        avg = np.mean(parts,0)
        ref = np.array([float(report[setting+'_'+k]) for k in ['AUC','ACC','TPR','FPR']])
        np.testing.assert_allclose(avg,ref,atol=.005,rtol=0)
        print('Table 3 /',setting,'hybrid audit:', avg.round(4),'report:',ref,'delta (pp):',(avg-ref).round(4))
    dest = ROOT/'outputs/recomputed.csv'
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['setting','seed','condition','source','model','auc_pct','acc_pct','tpr_pct','fpr_pct','R1_pct'])
        w.writerows(details)


if __name__=='__main__':
    run()
