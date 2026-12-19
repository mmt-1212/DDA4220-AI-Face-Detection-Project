"""Compare four training inputs for linear classifiers.

A uses originals, B uses JPEG80, C uses half-size images, and D samples
one of these views per image each epoch. Mean validation AUC across the
three views determines the checkpoint.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import common

SEEDS = (0, 1, 2)
HP = dict(lr=1e-3, weight_decay=1e-4, batch_size=256, epochs=100)

CONFIGS = ("A", "B", "C", "D")


def epoch_matrix(Xt, config, n, generator):
    """Sample a view per image for D and use a fixed view for A, B and C."""
    if config in ("A", "B", "C"):
        return Xt[{"A": "original", "B": "jpeg80", "C": "resize50"}[config]]
    idx = torch.randint(0, 3, (n,), generator=generator)
    stacked = torch.stack([Xt["original"], Xt["jpeg80"], Xt["resize50"]], dim=0)
    return stacked[idx, torch.arange(n)]


def head_scores(head, X_np):
    with torch.no_grad():
        return head(torch.from_numpy(X_np)).squeeze(1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.threads < 1:
        ap.error("--threads must be positive")
    common.configure_weights(args.weights_dir)
    data_root = Path(args.data_root) if args.data_root else common.DATA_ROOT
    out_root = Path(args.out_root) if args.out_root else common.OUT_ROOT

    torch.set_num_threads(args.threads)
    provenance = common.training_provenance(out_root, data_root)

    train_feats = {c: common.load_features(out_root, data_root, "train", c)
                   for c in common.TRAIN_CONDITIONS}
    val_feats = {c: common.load_features(out_root, data_root, "val", c)
                 for c in common.MODEL_SELECT_CONDITIONS}
    dim = train_feats["original"].shape[1]
    assert all(v.shape[1] == dim for v in train_feats.values())

    y_train = np.array([int(r["Target"]) for r in common.read_rows(data_root, "train")],
                       dtype=np.float32)
    y_val = np.array([int(r["Target"]) for r in common.read_rows(data_root, "val")],
                     dtype=np.int64)
    if len(np.unique(y_train)) != 2 or len(np.unique(y_val)) != 2:
        raise ValueError("Training and validation must both contain real and fake images")
    n = len(y_train)
    Xt = {c: torch.from_numpy(v) for c, v in train_feats.items()}
    y_train_t = torch.from_numpy(y_train)

    heads_dir = out_root / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for config in CONFIGS:
        for seed in SEEDS:
            t0 = time.time()
            torch.manual_seed(seed)
            # Keep minibatch order independent of the sampled views.
            shuffle_rng = torch.Generator().manual_seed(seed)
            condition_rng = torch.Generator().manual_seed(seed + 10000)
            head = nn.Linear(dim, 1)
            opt = torch.optim.AdamW(head.parameters(), lr=HP["lr"],
                                    weight_decay=HP["weight_decay"])
            best_auc, best_state, best_epoch = -1.0, None, -1
            curve = []
            train_loss = []
            for epoch in range(HP["epochs"]):
                X = epoch_matrix(Xt, config, n, condition_rng)
                perm = torch.randperm(n, generator=shuffle_rng)
                total_loss = 0.0
                for b in range(0, n, HP["batch_size"]):
                    j = perm[b:b + HP["batch_size"]]
                    logits = head(X[j]).squeeze(1)
                    loss = F.binary_cross_entropy_with_logits(logits, y_train_t[j])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total_loss += loss.item() * len(j)
                train_loss.append(total_loss / n)
                vaucs = [common.auc_score(y_val, head_scores(head, val_feats[c]))
                         for c in common.MODEL_SELECT_CONDITIONS]
                m = float(np.nanmean(vaucs))
                curve.append(m)
                if m > best_auc:
                    best_auc, best_epoch = m, epoch
                    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            if best_state is None:
                raise RuntimeError("No finite validation AUC; head was not saved")
            path = heads_dir / f"{config}_seed{seed}.pt"
            tmp = path.with_suffix(".tmp.pt")
            torch.save(dict(config=config, seed=seed, state=best_state,
                            best_epoch=best_epoch + 1, val_auc_best=best_auc,
                            curve=curve, train_loss=train_loss, hp=HP,
                            provenance=provenance,
                            smoke=(data_root / "SMOKE_ONLY.json").exists()), tmp)
            tmp.replace(path)
            dt = time.time() - t0
            summary.append((config, seed, best_epoch + 1, best_auc, dt))
            print(f"[L1-{config}] seed={seed} best_epoch={best_epoch + 1:3d} "
                  f"val_auc={best_auc:.4f} ({dt:.0f}s)", flush=True)

    with (heads_dir / "heads_summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "best_epoch", "val_auc_select_best", "seconds"])
        w.writerows(summary)
    print(f"done: {len(summary)} heads -> {heads_dir}")


if __name__ == "__main__":
    main()
