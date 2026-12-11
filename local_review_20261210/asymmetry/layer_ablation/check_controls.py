"""Independent checks of replay, layer pooling equivalence and GPU/CPU parity."""
import csv
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import torch
import run_ablation as run


def main():
    run.initialize()
    replay=[]
    for task in run.PROTO['tasks']:
        for normalization in run.NORMALIZATIONS:
            for seed in run.PROTO['seeds']:
                cp=torch.load(run.run_directory(task,'final_768',normalization,seed)/'head.pt',weights_only=True)
                if normalization=='raw':
                    old=torch.load(run.BASE/'runs'/task/'mlp/mixed3'/f'seed{seed}'/'head.pt',weights_only=True)
                    epoch=old['best_epoch']
                else:
                    old=torch.load(run.OUT.parent/'norm_trials/runs'/task/'unit_norm_scale18'/f'seed{seed}'/'head.pt',weights_only=True)
                    epoch=old['selected_epoch']
                error=max(float((cp['state'][k]-old['state'][k]).abs().max()) for k in old['state'])
                assert error==0 and cp['selected_epoch']==epoch
                assert cp['train_hashes']==old['train_hashes'] and cp['val_hashes']==old['val_hashes']
                replay.append(dict(task=task,normalization=normalization,seed=seed,state_max_error=error,selected_epoch=epoch))
    sample=list(csv.DictReader((run.OUT.parent/'sample_manifest.csv').open()))
    selected=[0,10,30,96,110,130,192,210,230]
    cpu=[];gpu=[]
    for i in selected:
        row=sample[i];assert row['split']=='train'
        with np.load(run.OUT.parent/'features/original'/f'{i//8*8:04d}.npz') as old:
            cpu.append(old['layers'][i%8].astype(np.float32))
        index=int(row['manifest_index'])
        shard=run.common.shard_path(run.common.feats_dir(run.OUT,True),'train','original',index//512)
        gpu.append(np.load(shard,allow_pickle=False)[index%512].astype(np.float32))
    cpu=np.stack(cpu);gpu=np.stack(gpu)
    cosine=(cpu*gpu).sum(-1)/(np.linalg.norm(cpu,axis=-1)*np.linalg.norm(gpu,axis=-1))
    assert cosine.min()>.99999
    group=7
    with zipfile.ZipFile(run.REVIEW/f'results/multilayer_six_20261203/group-{group:02d}-stargan-multi_mlp.zip') as archive:
        old=torch.load(io.BytesIO(archive.read('runs/stargan/multi_mlp/mixed3/seed0/head.pt')),weights_only=True)
    original=run.build_head('multi_mlp',1024,256);original.load_state_dict(old['state']);original.eval()
    pooled=run.build_head('mlp',1024,256)
    pooled.load_state_dict({'0.weight':old['state']['project.weight'],'0.bias':old['state']['project.bias'],
        '2.weight':old['state']['classifier.1.weight'],'2.bias':old['state']['classifier.1.bias']})
    pooled.eval()
    with torch.inference_mode():
        x=torch.from_numpy(gpu)
        s1=original(x);s2=pooled(x.mean(1))
        error=float((s1-s2).abs().max());torch.testing.assert_close(s1,s2,atol=1e-4,rtol=1e-4)
    report=dict(passed=True,baseline_replay=replay,
        gpu_vs_cpu=dict(n_images=len(selected),n_layer_vectors=cosine.size,minimum_per_layer_cosine=float(cosine.min()),
            max_absolute_fp16_cache_difference=float(np.abs(cpu-gpu).max())),
        all_layer_pooling_equivalence=dict(original='linear-project each layer, then average, ReLU, linear',
            candidate='average raw layer vectors, linear-project, ReLU, linear',n_images=len(selected),max_logit_error=error))
    run.common.atomic_json(run.OUT/'controls_verification.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
