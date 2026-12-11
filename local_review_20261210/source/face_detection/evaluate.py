"""Evaluate a validated checkpoint, including on external test-only manifests."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import common
from .metrics import binary_metrics, write_csv
from .models import MULTILAYER_HEADS, build_head
from .tasks import test_indices
from .train import scores_from


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--published-head", action="store_true", help="Released UnivFD head, probability threshold 0.5")
    parser.add_argument("--data-root", default=str(common.DATA_ROOT))
    parser.add_argument("--feature-root", default=str(common.OUT_ROOT))
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--test-source", choices=["all", "stargan", "vqgan"], default="all")
    parser.add_argument("--conditions", nargs="+", choices=common.TEST_CONDITIONS,
                        default=list(common.TEST_CONDITIONS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Threads must be positive")
    if args.out_root.exists() and any(args.out_root.iterdir()) and not args.overwrite:
        raise FileExistsError("Evaluation output already exists; choose a new path or --overwrite")
    common.configure_weights(args.weights_dir)
    torch.set_num_threads(args.threads)
    data, cache = Path(args.data_root).resolve(), Path(args.feature_root).resolve()
    all_rows = common.read_rows(data, "test")
    indices = test_indices(all_rows, args.test_source)
    rows = [all_rows[int(i)] for i in indices]
    if not rows or len({r["Target"] for r in rows}) != 2:
        raise ValueError("The test subset must contain both real and fake images")
    y = np.array([int(r["Target"]) for r in rows])
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["backbone_sha256"] != common.backbone_digest():
            raise ValueError("Checkpoint and feature backbone weights differ")
        if checkpoint["processing"] != common.processing_config():
            raise ValueError("Checkpoint and feature preprocessing differ")
        used = set(checkpoint["train_hashes"]) | set(checkpoint["val_hashes"])
        groups = set(checkpoint["train_groups"]) | set(checkpoint["val_groups"])
        for row in rows:
            if row["sha256"] in used or (row.get("source_group_id") and row["source_group_id"] in groups):
                raise ValueError("Test images/groups overlap training or validation")
        head = build_head(checkpoint["head"], checkpoint["input_dim"], checkpoint["hp"]["hidden_dim"])
        head.load_state_dict(checkpoint["state"])
        threshold = checkpoint["threshold_logit"]
        identity = dict(model=checkpoint["head"], task=checkpoint["task"],
                        augmentation=checkpoint["augmentation"], seed=checkpoint["seed"],
                        training_config_sha256=checkpoint["training_config_sha256"])
    else:
        weight, bias = common.load_original_head()
        head = build_head("linear")
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(weight).reshape(1, -1))
            head.bias.fill_(bias)
        threshold = 0.0
        checkpoint = {"backbone_sha256": common.backbone_digest()}
        identity = dict(model="published_univfd", task="reference", augmentation="published", seed="",
                        training_config_sha256=common.file_digest(common.FC_ORIG))
    multilayer = checkpoint.get("head") in MULTILAYER_HEADS
    if multilayer and checkpoint.get("representation") != common.multilayer_representation():
        raise ValueError("Checkpoint and cache use different intermediate feature representations")
    head.eval()
    identity.update(test_source=args.test_source,
                    dataset_manifest_sha256=common.file_digest(data / "test.csv"))
    metrics, predictions = [], []
    score_seconds = 0.0
    for condition in args.conditions:
        features = common.load_features(cache, data, "test", condition, multilayer)[indices]
        start = time.perf_counter()
        scores = scores_from(head, torch.from_numpy(features))
        score_seconds += time.perf_counter()-start
        metrics.append(dict(identity, condition=condition, **binary_metrics(y, scores, threshold)))
        probability = common.sigmoid(scores)
        for row, target, logit, prob in zip(rows, y, scores, probability):
            predictions.append(dict(identity, condition=condition, image_id=row["sha256"],
                                    source=row["source"], source_group_id=row.get("source_group_id", ""),
                                    path=row["path"], y_true=int(target), score_fake=float(prob),
                                    logit_fake=float(logit), y_pred=int(logit >= threshold)))
    args.out_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_root / "metrics_per_seed.csv", metrics)
    write_csv(args.out_root / "predictions.csv", predictions)
    common.atomic_json(args.out_root / "evaluation.json", dict(
        **identity, conditions=args.conditions, threshold_logit=threshold,
        checkpoint_sha256=common.file_digest(args.checkpoint) if args.checkpoint else common.file_digest(common.FC_ORIG),
        backbone_sha256=checkpoint["backbone_sha256"],
        smoke=(data / "SMOKE_ONLY.json").exists(), threshold_selected_on_test=False,
        head_parameters=sum(parameter.numel() for parameter in head.parameters()),
        head_score_seconds=score_seconds, head_score_images=len(rows)*len(args.conditions),
        feature_extraction_included=False,
        score_note="AP/AUC/EER use raw logits to preserve rankings; score_fake is sigmoid(logit_fake)."))
    for row in metrics:
        print(f"{row['condition']}: ACC={row['acc']:.4f} AP={row['ap']:.4f} "
              f"AUC={row['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
