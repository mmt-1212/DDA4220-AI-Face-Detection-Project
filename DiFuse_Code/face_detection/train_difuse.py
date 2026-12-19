"""Train the DiFuse branches and layer ablations from validated CLIP caches."""
import argparse
import time
import numpy as np
import torch
from torch.nn import functional as F

from . import common
from .metrics import write_csv
from .models import build_head
from .tasks import task_indices, check_disjoint
from .train import epoch_matrix

OUT = common.WORKSPACE / 'outputs/training'
CONDITIONS = common.MODEL_SELECT_CONDITIONS
PROTO = dict(selection_seed=20261201, epochs=100, views=CONDITIONS)
PROTO_SHA = common.json_digest(PROTO)


def transform(x,normalization):
    if normalization=='raw':return x
    return (18*x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)).astype(np.float32)


def score(model,x):
    with torch.inference_mode():
        return model(x).squeeze(-1).numpy().astype(np.float64)


def run_directory(task,representation,normalization,seed):
    return OUT/'runs'/task/representation/normalization/f'seed{seed}'


def fit(task,representation,normalization,seed,all_features,rows):
    directory=run_directory(task,representation,normalization,seed)
    inds={s:task_indices(rows[s],task,s,PROTO['selection_seed']) for s in ['train','val']}
    x={s:{c:torch.from_numpy(transform(all_features[s][c][representation][inds[s]],normalization)) for c in CONDITIONS} for s in inds}
    y={s:np.array([int(r['Target']) for r in rows[s]])[inds[s]] for s in inds}
    train_y=torch.from_numpy(y['train']).float();val_y=np.tile(y['val'],3)
    input_dim=x['train']['original'].shape[1]
    torch.manual_seed(seed)
    model=build_head('mlp',input_dim=input_dim,hidden_dim=256)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    shuffle=torch.Generator().manual_seed(seed)
    augmentation_rng=torch.Generator().manual_seed(seed+10000)
    history=[];best_key=None;started=time.monotonic()
    for epoch in range(1,101):
        model.train()
        current=epoch_matrix(x['train'],'mixed3',augmentation_rng)
        order=torch.randperm(len(current),generator=shuffle)
        total=0.
        for begin in range(0,len(current),256):
            batch=order[begin:begin+256]
            loss=F.binary_cross_entropy_with_logits(model(current[batch]).squeeze(-1),train_y[batch])
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward();optimizer.step()
            total+=float(loss.detach())*len(batch)
        model.eval()
        val_score=np.concatenate([score(model,x['val'][c]) for c in CONDITIONS])
        cutoff,acc,tpr,fpr=common.best_threshold(val_y,val_score)
        val_bce=float(F.binary_cross_entropy_with_logits(torch.from_numpy(val_score),torch.from_numpy(val_y).double()))
        history.append(dict(epoch=epoch,train_bce=total/len(current),val_acc=acc,val_tpr=tpr,val_fpr=fpr,val_bce=val_bce,threshold=cutoff))
        key=(acc,-fpr,-epoch)
        if best_key is None or key>best_key:
            best_key=key;best_epoch=epoch;best_cutoff=cutoff
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    metadata=dict(protocol_sha256=PROTO_SHA,task=task,representation=representation,normalization=normalization,
        seed=seed,input_dim=input_dim,hidden_dim=256,n_parameters=sum(p.numel() for p in model.parameters()),
        train_hashes=[rows['train'][int(i)]['sha256'] for i in inds['train']],
        val_hashes=[rows['val'][int(i)]['sha256'] for i in inds['val']],
        train_indices=inds['train'].tolist(),val_indices=inds['val'].tolist(),
        epochs=100,batch_size=256,lr=.001,weight_decay=.0001,loss='BCE mean',augmentation='mixed3',
        training_device='cpu',threads=4,train_seconds=time.monotonic()-started,
        backbone_sha256=common.backbone_digest(),validation_acc=best_key[0])
    directory.mkdir(parents=True,exist_ok=True)
    for filename,state,epoch,threshold in [('head.pt',best_state,best_epoch,best_cutoff),
            ('epoch100.pt',{k:v.detach().clone() for k,v in model.state_dict().items()},100,cutoff)]:
        cp=dict(metadata,state=state,selected_epoch=epoch,threshold=threshold)
        tmp=directory/(filename+'.tmp');torch.save(cp,tmp);tmp.replace(directory/filename)
    write_csv(directory/'history.csv',history)
    common.atomic_json(directory/'config.json',dict(metadata,selected_epoch=best_epoch,threshold=best_cutoff))
    print('TRAIN',task,representation,normalization,seed,'best_epoch',best_epoch,'seconds',round(metadata['train_seconds'],1),flush=True)



def features(split, condition, representation):
    multi = representation != "final_768"
    x = common.load_features(common.OUT_ROOT, common.DATA_ROOT, split, condition, multi)
    if not multi:
        return x
    if representation == "single19":
        return x[:, 18].astype(np.float32)
    if representation == "middle_12_22":
        x = x[:, 11:22]
    return x.mean(axis=1, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["stargan", "vqgan"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--branch", choices=["final_768", "single19", "all_01_24", "middle_12_22"])
    parser.add_argument("--normalization", choices=["raw", "unit18"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = {s: common.read_rows(common.DATA_ROOT, s) for s in ("train", "val")}
    check_disjoint(rows)
    for rep in ([args.branch] if args.branch else ["final_768", "single19"]):
        norm = args.normalization or ("raw" if rep == "final_768" else "unit18")
        values = {s: {c: {rep: features(s, c, rep)} for c in CONDITIONS} for s in rows}
        fit(args.task, rep, norm, args.seed, values, rows)


if __name__ == "__main__":
    main()
