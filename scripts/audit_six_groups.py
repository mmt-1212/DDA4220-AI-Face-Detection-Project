"""Independently check manifests, saved predictions, metrics and seed summaries."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
from sklearn import metrics
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_detection import common
from face_detection.models import build_head
from face_detection.tasks import task_indices, test_indices


def read_csv(path):
    with Path(path).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def near(actual, expected, message, tolerance=1e-12):
    if not np.isclose(float(actual), float(expected), rtol=0, atol=tolerance):
        raise AssertionError(f"{message}: {actual} != {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="Override the original machine's data path")
    parser.add_argument("--feature-root", type=Path, help="Override the original machine's feature cache path")
    parser.add_argument("--weights-dir", type=Path, help="Override the original machine's CLIP weights path")
    args = parser.parse_args()
    output = args.run_root.resolve()
    protocol = json.loads((output / "protocol.json").read_text())
    status = json.loads((output / "status.json").read_text())
    assert status["complete"] and all(c["returncode"] == 0 for c in status["commands"])
    assert status["protocol_sha256"] == common.file_digest(output / "protocol.json")
    for path, digest in protocol["code_sha256"].items():
        assert common.file_digest(ROOT / path) == digest, f"Code changed after protocol: {path}"
    data = (args.data_root or Path(protocol["data_root"])).expanduser().resolve()
    cache = (args.feature_root or Path(protocol["feature_root"])).expanduser().resolve()
    common.configure_weights(args.weights_dir or protocol["weights_dir"])
    torch.set_num_threads(protocol["runtime"]["threads"])
    assert common.backbone_digest() == protocol["backbone_sha256"]
    rows = {s: read_csv(data / f"{s}.csv") for s in ("train", "val", "test")}
    image_sets, group_sets = {}, {}
    for split, values in rows.items():
        assert common.file_digest(data / f"{split}.csv") == protocol["manifests"][split]
        image_sets[split] = {r["sha256"] for r in values}
        group_sets[split] = {r["source_group_id"] for r in values if r.get("source_group_id")}
        assert len(image_sets[split]) == len(values)
        for row in values:
            assert common.file_digest(data / row["path"]) == row["sha256"], row["path"]
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not image_sets[a] & image_sets[b]
        assert not group_sets[a] & group_sets[b]
    metric_names = ("acc", "ap", "roc_auc", "balanced_accuracy", "tpr", "fpr", "eer")
    records, paired, checkpoints = [], {}, []
    prediction_count = 0
    max_logit_difference = 0.0
    for group in protocol["groups"]:
        task, head_name = group["task"], group["head"]
        selected = {s: task_indices(rows[s], task, s, protocol["selection_seed"])
                    for s in ("train", "val")}
        selected["test"] = test_indices(rows["test"], group["test_source"])
        for split, indices in selected.items():
            digest = common.json_digest([rows[split][int(i)]["sha256"] for i in indices])
            assert digest == group["subset_sha256"][split]
        for seed in protocol["seeds"]:
            directory = output / "runs" / task / head_name / "mixed3" / f"seed{seed}"
            checkpoint = torch.load(directory / "head.pt", weights_only=True, map_location="cpu")
            assert checkpoint["head"] == head_name and checkpoint["task"] == task
            assert checkpoint["seed"] == seed and not checkpoint["smoke"]
            assert checkpoint["backbone_sha256"] == protocol["backbone_sha256"]
            assert checkpoint["augmentation"] == protocol["augmentation"]
            assert checkpoint["selection_seed"] == protocol["selection_seed"]
            assert checkpoint["processing"] == common.processing_config()
            for key in ("epochs", "batch_size", "lr", "weight_decay", "hidden_dim", "optimizer"):
                assert checkpoint["hp"][key] == protocol[key]
            base = {k: v for k, v in checkpoint.items() if k not in (
                "training_config_sha256", "seed", "state", "best_epoch", "threshold_logit", "validation_acc")}
            assert common.json_digest(base) == checkpoint["training_config_sha256"]
            for split in ("train", "val"):
                indices = selected[split]
                assert checkpoint[f"{split}_indices"] == indices.tolist()
                assert checkpoint[f"{split}_hashes"] == [rows[split][int(i)]["sha256"] for i in indices]
                assert set(checkpoint[f"{split}_groups"]) == {
                    rows[split][int(i)]["source_group_id"] for i in indices
                    if rows[split][int(i)].get("source_group_id")}
            for key, contract in checkpoint["feature_provenance"].items():
                assert contract == protocol["feature_cache"][key]["contract_sha256"]
            history = read_csv(directory / "history.csv")
            assert len(history) == protocol["epochs"]
            best = max(history, key=lambda r: (float(r["val_acc"]), -float(r["val_fpr"]), -int(r["epoch"])))
            assert int(best["epoch"]) == checkpoint["best_epoch"]
            near(best["threshold_logit"], checkpoint["threshold_logit"], "saved threshold")
            near(best["val_acc"], checkpoint["validation_acc"], "saved validation ACC")
            model = build_head(head_name, checkpoint["input_dim"], checkpoint["hp"]["hidden_dim"])
            model.load_state_dict(checkpoint["state"])
            model.eval()
            val_y = np.tile([int(rows["val"][int(i)]["Target"]) for i in selected["val"]], 3)
            val_scores = []
            for condition in protocol["validation_conditions"]:
                x = common.load_features(cache, data, "val", condition)[selected["val"]]
                with torch.no_grad():
                    val_scores.extend(model(torch.from_numpy(x)).squeeze(1).numpy().tolist())
            near(metrics.accuracy_score(val_y, np.asarray(val_scores) >= checkpoint["threshold_logit"]),
                 checkpoint["validation_acc"], "replayed validation ACC")
            evaluation = json.loads((directory / "evaluation/evaluation.json").read_text())
            assert not evaluation["threshold_selected_on_test"] and not evaluation["smoke"]
            assert evaluation["checkpoint_sha256"] == common.file_digest(directory / "head.pt")
            near(evaluation["threshold_logit"], checkpoint["threshold_logit"], "evaluation threshold")
            by_condition = defaultdict(list)
            for row in read_csv(directory / "evaluation/predictions.csv"):
                by_condition[row["condition"]].append(row)
            saved_metrics = read_csv(directory / "evaluation/metrics_per_seed.csv")
            assert set(by_condition) == set(protocol["test_conditions"])
            assert len(saved_metrics) == len(protocol["test_conditions"])
            for saved in saved_metrics:
                condition = saved["condition"]
                prediction_rows = by_condition[condition]
                expected_rows = [rows["test"][int(i)] for i in selected["test"]]
                assert len(prediction_rows) == len(expected_rows)
                for p, r in zip(prediction_rows, expected_rows):
                    for key in ("path", "source", "source_group_id"):
                        assert p[key] == r.get(key, "")
                    assert p["image_id"] == r["sha256"] and p["y_true"] == r["Target"]
                    for key in ("model", "task", "seed", "training_config_sha256", "test_source"):
                        assert p[key] == saved[key]
                y = np.array([int(p["y_true"]) for p in prediction_rows])
                scores = np.array([float(p["logit_fake"]) for p in prediction_rows])
                prediction = np.array([int(p["y_pred"]) for p in prediction_rows])
                assert np.isfinite(scores).all()
                assert np.array_equal(prediction, scores >= checkpoint["threshold_logit"])
                assert np.allclose([float(p["score_fake"]) for p in prediction_rows],
                                   common.sigmoid(scores), rtol=0, atol=1e-15)
                tn, fp, fn, tp = metrics.confusion_matrix(y, prediction, labels=[0, 1]).ravel()
                fpr, tpr, _ = metrics.roc_curve(y, scores, drop_intermediate=False)
                independent = dict(acc=metrics.accuracy_score(y, prediction),
                    ap=metrics.average_precision_score(y, scores), roc_auc=metrics.roc_auc_score(y, scores),
                    balanced_accuracy=metrics.balanced_accuracy_score(y, prediction),
                    tpr=tp/(tp+fn), fpr=fp/(fp+tn), eer=np.interp(0, fpr+tpr-1, fpr),
                    tp=tp, tn=tn, fp=fp, fn=fn, n_real=tn+fp, n_fake=tp+fn)
                for key, value in independent.items():
                    near(saved[key], value, f"group{group['group']}/seed{seed}/{condition}/{key}")
                # Check a deterministic spread of logits with NumPy forward passes.
                positions = np.unique(np.linspace(0, len(y)-1, 32, dtype=int))
                x = common.load_features(cache, data, "test", condition)[selected["test"][positions]]
                state = {k: v.numpy() for k, v in checkpoint["state"].items()}
                if head_name == "linear":
                    replay = x @ state["weight"].T + state["bias"]
                else:
                    replay = np.maximum(x @ state["0.weight"].T + state["0.bias"], 0)
                    replay = replay @ state["2.weight"].T + state["2.bias"]
                error = float(np.max(np.abs(replay.ravel()-scores[positions])))
                max_logit_difference = max(max_logit_difference, error)
                assert error < 1e-4, f"NumPy logit replay mismatch: {error}"
                records.append(saved)
                paired[(task, head_name, seed, condition)] = independent["acc"]
                prediction_count += len(y)
            cost = json.loads((directory / "costs.json").read_text())
            parameters = sum(p.numel() for p in model.parameters())
            assert parameters == cost["head_parameters"] == evaluation["head_parameters"]
            checkpoints.append(dict(group=group["group"], task=task, head=head_name, seed=seed,
                best_epoch=checkpoint["best_epoch"], validation_acc=checkpoint["validation_acc"],
                threshold_logit=checkpoint["threshold_logit"], head_parameters=parameters,
                train_seconds=cost["train_seconds"], checkpoint_sha256=common.file_digest(directory / "head.pt")))
            print(f"Verified group{group['group']}/seed{seed}", flush=True)
    summary = read_csv(output / "metrics_summary.csv")
    assert len(checkpoints) == 18 and len(records) == 144 and len(summary) == 48
    assert prediction_count == 480000
    for saved in summary:
        values = [r for r in records if all(r[k] == saved[k] for k in (
            "model", "task", "augmentation", "training_config_sha256", "test_source",
            "dataset_manifest_sha256", "condition"))]
        assert len(values) == 3 and {r["seed"] for r in values} == {"0", "1", "2"}
        for key in metric_names:
            series = [float(r[key]) for r in values]
            near(saved[f"{key}_mean"], np.mean(series), f"summary {key} mean")
            near(saved[f"{key}_std"], np.std(series, ddof=1), f"summary {key} sample SD")
    deltas = []
    for task in ("both", "stargan", "vqgan"):
        for condition in protocol["test_conditions"]:
            values = [paired[(task, "mlp", s, condition)]-paired[(task, "linear", s, condition)]
                      for s in protocol["seeds"]]
            deltas.append(dict(task=task, condition=condition, delta_acc_mean=float(np.mean(values)),
                               delta_acc_std=float(np.std(values, ddof=1)), seed_deltas=values))
    artifact_hashes = {str(p.relative_to(output)): common.file_digest(p)
                       for p in sorted(output.rglob("*")) if p.is_file() and p.name != "audit.json"}
    common.atomic_json(output / "audit.json", dict(passed=True, n_checkpoints=18,
        n_seed_condition_metrics=144, n_summary_rows=48, n_prediction_rows=prediction_count,
        unique_original_images=12000, exact_image_cross_split_overlap=0,
        supplied_source_group_cross_split_overlap=0,
        all_original_image_hashes_verified=True, all_reported_metrics_independently_recomputed=True,
        saved_validation_checkpoints_replayed=True, sampled_numpy_logit_max_absolute_difference=max_logit_difference,
        protocol_sha256=common.file_digest(output / "protocol.json"),
        audit_script_sha256=common.file_digest(Path(__file__)),
        artifact_sha256=artifact_hashes,
        checkpoints=checkpoints, paired_acc_deltas=deltas))
    print("PASS: 18 checkpoints, 144 metric rows, 480,000 predictions, 48 summary rows.")


if __name__ == "__main__":
    main()
