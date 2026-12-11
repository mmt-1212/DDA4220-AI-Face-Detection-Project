"""Train portable Linear/MLP baselines on verified final-layer CLIP caches."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import common
from .metrics import binary_metrics, write_csv
from .models import (HEADS, MULTILAYER_HEADS, RINE_CONTRAST_WEIGHT, RINE_PROJECTION_DEPTH,
                     RINE_TEMPERATURE, build_head, supervised_contrastive)
from .tasks import TASKS, check_disjoint, task_indices


def epoch_matrix(features, augmentation, generator):
    if augmentation != "mixed3":
        return features[augmentation]
    n = len(features["original"])
    if features["original"].ndim == 3:
        choices = torch.randint(0, len(common.TRAIN_CONDITIONS), (n,), generator=generator)
        selected = torch.empty_like(features["original"])
        for index, condition in enumerate(common.TRAIN_CONDITIONS):
            mask = choices == index
            selected[mask] = features[condition][mask]
        return selected
    views = torch.stack([features[c] for c in common.TRAIN_CONDITIONS])
    choices = torch.randint(0, len(views), (n,), generator=generator)
    return views[choices, torch.arange(n)]


def scores_from(head, features):
    with torch.no_grad():
        device = next(head.parameters()).device
        if features.ndim == 2:
            return head(features.to(device)).squeeze(1).cpu().numpy().astype(np.float64)
        return np.concatenate([head(batch.to(device=device, dtype=torch.float32)).squeeze(1)
                               .cpu().numpy().astype(np.float64) for batch in features.split(256)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(common.DATA_ROOT))
    parser.add_argument("--feature-root", default=str(common.OUT_ROOT))
    parser.add_argument("--out-root", default=str(common.WORKSPACE / "outputs/runs"))
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--head", choices=HEADS, required=True)
    parser.add_argument("--task", choices=TASKS, default="both")
    parser.add_argument("--augmentation", choices=[*common.TRAIN_CONDITIONS, "mixed3"],
                        default="mixed3")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--selection-seed", type=int, default=20261201)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--head-device", choices=["cpu", "cuda", "mps", "auto"], default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden_dim, args.threads) < 1:
        parser.error("Epochs, batch size, hidden dimension and threads must be positive")
    if args.lr <= 0 or args.weight_decay < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Invalid optimizer settings or duplicate seeds")
    common.configure_weights(args.weights_dir)
    torch.set_num_threads(args.threads)
    data = Path(args.data_root).resolve()
    cache = Path(args.feature_root).resolve()
    output = Path(args.out_root).resolve() / args.task / args.head / args.augmentation
    directories = {seed: output / f"seed{seed}" for seed in args.seeds}
    for directory in directories.values():
        if directory.exists() and any(directory.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Existing run: {directory}; choose a new output or --overwrite")
    rows = {split: common.read_rows(data, split) for split in ("train", "val")}
    # Read test metadata solely to detect leakage; no test scores/labels select a model.
    check_disjoint({**rows, "test": common.read_rows(data, "test")})
    indices = {split: task_indices(value, args.task, split, args.selection_seed)
               for split, value in rows.items()}
    labels = {split: np.array([int(r["Target"]) for r in rows[split]])[indices[split]]
              for split in rows}
    multilayer = args.head in MULTILAYER_HEADS
    device = common.select_device(args.head_device)
    input_dim = common.MULTILAYER_SHAPE[-1] if multilayer else common.FEATURE_DIM
    provenance = common.training_provenance(cache, data, multilayer)
    features = {split: {condition: torch.from_numpy(common.load_features(
        cache, data, split, condition, multilayer)[indices[split]])
        for condition in common.TRAIN_CONDITIONS} for split in rows}
    train_y = torch.from_numpy(labels["train"]).float()
    val_y = np.tile(labels["val"], len(common.MODEL_SELECT_CONDITIONS))
    hp = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
              weight_decay=args.weight_decay, optimizer="AdamW", hidden_dim=args.hidden_dim)
    if args.head == "rine":
        hp.update(projection_depth=RINE_PROJECTION_DEPTH, contrast_temperature=RINE_TEMPERATURE,
                  contrast_weight=RINE_CONTRAST_WEIGHT, loss="(BCE sum + weight * SupCon mean) / batch")
    base = dict(head=args.head, task=args.task, augmentation=args.augmentation,
                input_dim=input_dim, hp=hp, selection_seed=args.selection_seed,
                backbone_sha256=common.backbone_digest(), processing=common.processing_config(),
                feature_provenance=provenance,
                selection="pooled validation ACC; ties lower FPR, then earlier epoch",
                smoke=(data / "SMOKE_ONLY.json").exists())
    if multilayer:
        base.update(representation=common.multilayer_representation(), training_device=device)
    for split in rows:
        selected = [rows[split][int(i)] for i in indices[split]]
        base[f"{split}_hashes"] = [r["sha256"] for r in selected]
        base[f"{split}_groups"] = sorted({r.get("source_group_id", "") for r in selected}
                                         - {""})
        base[f"{split}_indices"] = indices[split].tolist()
    base["training_config_sha256"] = common.json_digest(base)
    for seed, directory in directories.items():
        started = time.monotonic()
        torch.manual_seed(seed)
        head = build_head(args.head, input_dim, args.hidden_dim).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
        shuffle = torch.Generator().manual_seed(seed)
        augmentation_rng = torch.Generator().manual_seed(seed + 10000)
        history, best_key, best_state = [], None, None
        best_epoch, best_threshold = None, None
        for epoch in range(1, args.epochs + 1):
            head.train()
            x = epoch_matrix(features["train"], args.augmentation, augmentation_rng)
            order = torch.randperm(len(x), generator=shuffle)
            total_bce = 0.0
            total_contrast = 0.0
            for start in range(0, len(x), args.batch_size):
                batch = order[start:start+args.batch_size]
                xb = x[batch].to(device=device, dtype=torch.float32)
                yb = train_y[batch].to(device)
                if args.head == "rine":
                    logits, embedding = head(xb, return_embedding=True)
                    contrast = supervised_contrastive(embedding, yb)
                    bce = F.binary_cross_entropy_with_logits(logits.squeeze(1), yb, reduction="sum") / len(batch)
                    loss = bce + RINE_CONTRAST_WEIGHT * contrast / len(batch)
                    total_contrast += float(contrast.detach())
                else:
                    bce = F.binary_cross_entropy_with_logits(head(xb).squeeze(1), yb)
                    loss = bce
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_bce += float(bce.detach()) * len(batch)
            head.eval()
            val_score = np.concatenate([scores_from(head, features["val"][condition])
                                        for condition in common.MODEL_SELECT_CONDITIONS])
            threshold, acc, _, fpr = common.best_threshold(val_y, val_score)
            metrics = binary_metrics(val_y, val_score, threshold)
            history.append(dict(epoch=epoch, train_bce=total_bce/len(x),
                                val_acc=acc, val_ap=metrics["ap"],
                                val_roc_auc=metrics["roc_auc"], val_fpr=fpr,
                                threshold_logit=threshold))
            if args.head == "rine":
                history[-1]["train_supcon_weighted"] = RINE_CONTRAST_WEIGHT * total_contrast / len(x)
                history[-1]["train_loss"] = (total_bce + RINE_CONTRAST_WEIGHT * total_contrast) / len(x)
            if multilayer and (epoch == 1 or epoch % 10 == 0 or epoch == args.epochs):
                print(f"seed={seed} epoch={epoch}/{args.epochs} val_ACC={acc:.4f}", flush=True)
            key = (acc, -fpr, -epoch)
            if best_key is None or key > best_key:
                best_key, best_epoch, best_threshold = key, epoch, threshold
                best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = dict(base, seed=seed, state=best_state, best_epoch=best_epoch,
                          threshold_logit=best_threshold, validation_acc=best_key[0])
        temp = directory / "head.tmp.pt"
        torch.save(checkpoint, temp)
        temp.replace(directory / "head.pt")
        common.atomic_json(directory / "config.json", {key: value for key, value in checkpoint.items()
                                                        if key != "state"})
        write_csv(directory / "history.csv", history)
        common.atomic_json(directory / "costs.json", dict(
            head_parameters=sum(parameter.numel() for parameter in head.parameters()),
            train_seconds=time.monotonic()-started, training_device=device,
            threads=args.threads, feature_extraction_included=False))
        print(f"{args.task}/{args.head}/{args.augmentation}/seed{seed}: "
              f"epoch={best_epoch}, val_ACC={best_key[0]:.4f} -> {directory}", flush=True)


if __name__ == "__main__":
    main()
