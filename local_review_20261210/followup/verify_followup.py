"""Check new training records, selection protocol, and comparison completeness."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import torch

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'audit_fusion'))
import diagnose as audit


def main():
    records=[]
    for path in sorted((OUT/'jpeg_control_runs').glob('*/*/*/seed*/head.pt')):
        cp=torch.load(path,weights_only=True,map_location='cpu')
        history=audit.read_csv((path.parent/'history.csv').open())
        best=max(history,key=lambda r:(float(r['val_acc']),-float(r['val_fpr']),-int(r['epoch'])))
        assert len(history)==100
        assert cp['best_epoch']==int(best['epoch'])
        assert cp['threshold_logit']==float(best['threshold_logit'])
        assert cp['validation_acc']==float(best['val_acc'])
        assert cp['hp']==dict(epochs=100,batch_size=256,lr=.001,weight_decay=.0001,optimizer='AdamW',hidden_dim=256)
        original=torch.load(audit.BASE/'runs'/cp['task']/'linear'/'mixed3'/f"seed{cp['seed']}"/'head.pt',weights_only=True,map_location='cpu')
        for key in ['train_hashes','val_hashes','train_indices','val_indices','backbone_sha256','processing','feature_provenance']:
            assert cp[key]==original[key],key
        records.append(dict(task=cp['task'],augmentation=cp['augmentation'],seed=cp['seed'],best_epoch=cp['best_epoch'],passed=True))
    assert len(records)==12
    calibration=audit.read_csv((OUT/'calibration_metrics.csv').open())
    assert len(calibration)==2016
    by_run=defaultdict(list)
    for r in calibration:by_run[r['task'],r['head'],r['seed'],r['condition']].append(r)
    for rows in by_run.values():
        assert len(rows)==7
        # Threshold changes leave the score ranking unchanged.
        assert len(set(r['roc_auc'] for r in rows))==1
        assert len(set(r['ap'] for r in rows))==1
    pilot=audit.read_csv((OUT/'jpeg_control_metrics.csv').open())
    assert len(pilot)==864
    archived=audit.read_csv((audit.OUT/'diagnostic_metrics.csv').open())
    idx={(r['task'],r['seed'],r['condition'],r['rule']):r for r in archived if r['head']=='linear'}
    largest=0.0
    for r in pilot:
        target='vqgan' if r['task']=='stargan' else 'stargan'
        if r['augmentation']=='mixed3' and r['test_fake_source']==target:
            old=idx[r['task'],r['seed'],r['condition'],r['rule']]
            for metric in ['acc','roc_auc','ap','tpr','fpr']:
                difference=abs(float(r[metric])-float(old[metric]));largest=max(largest,difference)
                assert difference<1e-5,(r,metric,difference)
    report=dict(passed=True,new_runs=records,calibration_rows=len(calibration),pilot_rows=len(pilot),
                mixed3_baseline_metric_max_difference=largest,threshold_change_preserves_auc_ap=True)
    (OUT/'followup_verification.json').write_text(json.dumps(report,indent=2))
    print('PASS',len(records),'new Linear runs; fixed-rule comparisons; original baseline replay max difference',largest)


if __name__=='__main__':main()
