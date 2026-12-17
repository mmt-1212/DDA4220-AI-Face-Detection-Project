"""Paired CLIP layer control and an evaluation of the archived epoch-100 RINE."""
import argparse
import csv
import gzip
import hashlib
import io
import os
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.nn.functional import binary_cross_entropy_with_logits

from face_detection import common
from face_detection.metrics import binary_metrics, write_csv
from face_detection.models import build_head
from face_detection.tasks import check_disjoint, task_indices, test_indices
from face_detection.train import epoch_matrix, scores_from
from run_paths import CACHE, DATA, OUT, ROOT


DIRECTIONS = {"stargan": "vqgan", "vqgan": "stargan"}
LAYERS = {"layer18": 17, "layer19": 18, "layer20": 19}
CONTROLS = ("final_raw", "final_l2_18", *LAYERS)
RINE_SHA = {
    "stargan": (
        "b752bd98c24c9b14b607ff097b0f66cc21ee1f5d",
        "04d1a02cd11d66bc28e99a530044ef48b2c3c637",
        "04001289c91f9c45aa9186fdf58f14b386705ff5",
    ),
    "vqgan": (
        "f5eb86ec3f89664d18e97d0a32a44666ebed5e30",
        "fd6d1d89de5bf60fca45f137f91ea171f97bc7f8",
        "6c4b24a808c30dde5889198c7bc8253c007efead",
    ),
}


def normalize(features):
    features = features.astype(np.float32, copy=False)
    return np.ascontiguousarray(
        18 * features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-12)
    )


def read_views(split, condition, include_rine=False):
    layers = common.load_features(CACHE, DATA, split, condition, multilayer=True)
    final = common.load_features(CACHE, DATA, split, condition)
    views = {"final_raw": final, "final_l2_18": normalize(final)}
    views.update({name: normalize(layers[:, index, :]) for name, index in LAYERS.items()})
    if include_rine:
        views["rine"] = layers
    return views


def fit_head(views, labels, seed, augmentation="mixed3"):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    augment = torch.Generator().manual_seed(seed + 10000)
    head = build_head("mlp", views["original"].shape[-1])
    opt = torch.optim.AdamW(head.parameters(), lr=common.HP["lr"],
                            weight_decay=common.HP["weight_decay"])
    for _ in range(common.HP["epochs"]):
        epoch = epoch_matrix(views, augmentation, augment)
        for idx in torch.randperm(len(labels), generator=shuffle).split(common.HP["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = binary_cross_entropy_with_logits(head(epoch[idx]).squeeze(1), labels[idx])
            loss.backward()
            opt.step()
    return head.eval()


def head_path(task, name, seed):
    return OUT / "heads" / f"{task}-{name}-seed{seed}-epoch100.pt"


def fit(rows):
    features = {condition: read_views("train", condition) for condition in common.TRAIN_CONDITIONS}
    for task in DIRECTIONS:
        ids = task_indices(rows, task, "train")
        labels = torch.tensor([float(rows[i]["Target"]) for i in ids])
        for model in CONTROLS:
            filtered = {c: torch.from_numpy(f[model][ids]) for c, f in features.items()}
            for seed in common.SEEDS:
                destination = head_path(task, model, seed)
                if destination.exists():
                    continue
                head = fit_head(filtered, labels, seed)
                temp = destination.with_suffix(f".{os.getpid()}.tmp")
                torch.save(dict(state=head.state_dict(), input_dim=filtered["original"].shape[-1]), temp)
                temp.replace(destination)
                print(f"Fitted {task}/{model}/seed{seed} on {len(labels)} images", flush=True)


def read_head(task, model, seed):
    if model == "rine":
        group = {"stargan": "08", "vqgan": "12"}[task]
        path = ROOT / "checkpoints" / f"group-{group}-seed{seed}-checkpoints.zip"
        payload = path.read_bytes()
        header = f"blob {len(payload)}\0".encode()
        if hashlib.sha1(header + payload).hexdigest() != RINE_SHA[task][seed]:
            raise RuntimeError(f"Published Git SHA mismatch: {path}")
        with ZipFile(io.BytesIO(payload)) as archive:
            name = f"{task}/rine/mixed3/seed{seed}/checkpoints/epoch-100.pt"
            checkpoint = torch.load(io.BytesIO(archive.read(name)), map_location="cpu", weights_only=True)
        if (checkpoint["head"], checkpoint["task"], checkpoint["input_dim"]) != ("rine", task, 1024):
            raise RuntimeError(f"Unexpected RINE architecture or training task: {path}")
        if checkpoint["backbone_sha256"] != common.backbone_digest():
            raise RuntimeError(f"Different CLIP backbone: {path}")
        original_prep = checkpoint["processing"]
        if original_prep["implementation_sha256"] != common.processing_config()["implementation_sha256"]:
            raise RuntimeError(f"Different image-processing implementation: {path}")
        head = build_head("rine", checkpoint["input_dim"], checkpoint["hp"]["hidden_dim"])
    else:
        checkpoint = torch.load(head_path(task, model, seed), map_location="cpu", weights_only=True)
        head = build_head("mlp", checkpoint["input_dim"])
    head.load_state_dict(checkpoint["state"], strict=True)
    return head.eval()


def target_threshold(scores, percent):
    """Lowest shared threshold allowing at most floor(n*percent/100) real errors per condition."""
    bounds = []
    for condition in common.MODEL_SELECT_CONDITIONS:
        ordered = np.sort(scores[condition])
        allowed = len(ordered) * percent // 100
        bounds.append(np.nextafter(ordered[-allowed - 1], np.inf))
    return max(bounds)


def scores_for(head, features):
    return scores_from(head, torch.from_numpy(np.asarray(features)))


def archive_thresholds():
    path = OUT.parent / "git_only_ablation_audit" / "03_epoch100_validation_thresholds_and_test_bounds.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {(r["task"], int(r["seed"])): float(r["val1_threshold"])
                for r in csv.DictReader(file) if r["model"] == "rine"}


def evaluate(rows, conditions):
    heads = {(task, model, seed): read_head(task, model, seed)
             for task in DIRECTIONS for model in (*CONTROLS, "rine") for seed in common.SEEDS}
    archive_vals = archive_thresholds()
    real_mask = np.array([r["Target"] == "0" for r in rows["val"]])
    val = {key: {} for key in heads}
    for condition in common.MODEL_SELECT_CONDITIONS:
        features = read_views("val", condition, include_rine=True)
        for key, head in heads.items():
            val[key][condition] = scores_for(head, features[key[1]][real_mask])
    threshold = {key: target_threshold(scores, 1) for key, scores in val.items()}
    val_metrics = [
        dict(train=task, model=model, seed=seed, threshold=threshold[task, model, seed],
             archive_val_threshold=archive_vals.get((task, seed), "") if model == "rine" else "",
             **{f"fpr_{c}": float((s >= threshold[task, model, seed]).mean()) for c, s in scores.items()})
        for (task, model, seed), scores in val.items()
    ]
    write_csv(OUT / "validation_thresholds.csv", val_metrics)
    for condition in conditions:
        features = read_views("test", condition, include_rine=True)
        score_destination = OUT / f"scores_{condition}.csv.gz"
        temp = score_destination.with_suffix(".tmp")
        results = []
        with gzip.open(temp, "wt", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("train", "unseen", "model", "seed", "sha256", "label", "logit"))
            for task, target in DIRECTIONS.items():
                ids = test_indices(rows["test"], target)
                labels = np.array([int(rows["test"][i]["Target"]) for i in ids])
                hashes = [rows["test"][i]["sha256"] for i in ids]
                for model in (*CONTROLS, "rine"):
                    for seed in common.SEEDS:
                        key = task, model, seed
                        test = scores_for(heads[key], features[model][ids])
                        writer.writerows((task, target, model, seed, digest, label, score)
                                         for digest, label, score in zip(hashes, labels, test, strict=True))
                        cut = threshold[key]
                        roc_fpr, roc_tpr, _ = roc_curve(labels, test, drop_intermediate=False)
                        archived = (binary_metrics(labels, test, archive_vals[task, seed])
                                    if model == "rine" else {})
                        results.append(dict(train=task, unseen=target, model=model, seed=seed,
                                            condition=condition, epoch=100, threshold=cut,
                                            **binary_metrics(labels, test, cut),
                                            test_roc_tpr_fpr1=float(roc_tpr[roc_fpr <= .01].max()),
                                            test_roc_tpr_fpr5=float(roc_tpr[roc_fpr <= .05].max()),
                                            archived_threshold_tpr=archived.get("tpr", ""),
                                            archived_threshold_fpr=archived.get("fpr", "")))
        temp.replace(score_destination)
        write_csv(OUT / f"metrics_{condition}.csv", results)
        print(f"Evaluated {condition}: {len(results)} task/model/seed points", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--conditions", nargs="+", choices=common.TEST_CONDITIONS,
                        default=common.TEST_CONDITIONS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    common.configure_weights(ROOT / "weights")
    (OUT / "heads").mkdir(parents=True, exist_ok=True)
    rows = {split: common.read_rows(DATA, split) for split in ("train", "val", "test")}
    check_disjoint(rows)
    if args.stage == "fit":
        fit(rows["train"])
    else:
        evaluate(rows, args.conditions)


if __name__ == "__main__":
    main()
