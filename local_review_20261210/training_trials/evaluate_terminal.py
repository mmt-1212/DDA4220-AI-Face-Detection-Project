"""Compare every candidate at the same 100-epoch training horizon."""
import json
import torch
from run_trials import OUT, SPECS, COMMON, audit, evaluate


def main():
    (OUT/'terminal_protocol.json').write_text(json.dumps(dict(
        variants=list(SPECS),checkpoint='epoch100.pt for all candidates',
        new_training=False,aim='Control for different validation-selected stopping epochs',
        thresholds=['original','validation_real_fpr_1pct','validation_real_fpr_5pct'],
        fit_test=False,primary_analysis=False),indent=2))
    torch.set_num_threads(4)
    COMMON.configure_weights(audit.ROOT.parent/'AI-Face-FairnessBench/weights/univfd')
    rows={s:COMMON.read_rows(audit.DATA,s) for s in ['train','val','test']}
    vf={c:torch.from_numpy(COMMON.load_features(audit.CACHE,audit.DATA,'val',c)) for c in COMMON.MODEL_SELECT_CONDITIONS}
    tf={c:torch.from_numpy(COMMON.load_features(audit.CACHE,audit.DATA,'test',c)) for c in COMMON.TEST_CONDITIONS}
    evaluate(vf,tf,rows,terminal_only=True)
    print('TERMINAL COMPLETE',flush=True)


if __name__=='__main__':main()
