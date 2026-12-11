"""Freeze a protocol, train six baseline or multilayer groups, then evaluate all saved heads.

Run from the repository root. Existing output directories are never overwritten.
Datasets, weights, caches and outputs remain local.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_detection import common
from face_detection.models import RINE_CONTRAST_WEIGHT, RINE_PROJECTION_DEPTH, RINE_TEMPERATURE
from face_detection.tasks import check_disjoint, task_indices, test_indices

GROUPS = [(1, "both", "linear", "all"), (2, "both", "mlp", "all"),
          (5, "stargan", "linear", "vqgan"), (6, "stargan", "mlp", "vqgan"),
          (9, "vqgan", "linear", "stargan"), (10, "vqgan", "mlp", "stargan")]

MULTILAYER_GROUPS = [(3, "both", "multi_mlp", "all"), (4, "both", "rine", "all"),
                     (7, "stargan", "multi_mlp", "vqgan"), (8, "stargan", "rine", "vqgan"),
                     (11, "vqgan", "multi_mlp", "stargan"), (12, "vqgan", "rine", "stargan")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--feature-root", required=True, type=Path)
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--multilayer", action="store_true", help="Run groups 3/4/7/8/11/12")
    parser.add_argument("--head-device", choices=["cpu", "cuda", "mps", "auto"], default="cpu")
    args = parser.parse_args()
    group_specs = MULTILAYER_GROUPS if args.multilayer else GROUPS
    device = common.select_device(args.head_device)
    for name in ("data_root", "feature_root", "weights_dir", "out_root"):
        setattr(args, name, getattr(args, name).resolve())
    if args.out_root.exists() and any(args.out_root.iterdir()):
        raise FileExistsError(f"Use a new empty output directory: {args.out_root}")
    common.configure_weights(args.weights_dir)
    rows = {s: common.read_rows(args.data_root, s) for s in ("train", "val", "test")}
    check_disjoint(rows)
    if (args.data_root / "SMOKE_ONLY.json").exists():
        raise ValueError("This runner requires the full dataset, not smoke-test data")
    cache = {}
    for split, conditions in (("train", common.TRAIN_CONDITIONS),
                              ("val", common.MODEL_SELECT_CONDITIONS),
                              ("test", common.TEST_CONDITIONS)):
        for condition in conditions:
            features = common.load_features(args.feature_root, args.data_root, split, condition, args.multilayer)
            cache[f"{split}/{condition}"] = dict(shape=list(features.shape),
                contract_sha256=common.json_digest(common.feature_metadata(
                    args.feature_root, args.data_root, split, condition, args.multilayer)))
    selection_seed = 20261201
    groups = []
    for number, task, head, test_source in group_specs:
        subsets = {s: task_indices(rows[s], task, s, selection_seed) for s in ("train", "val")}
        subsets["test"] = test_indices(rows["test"], test_source)
        groups.append(dict(group=number, task=task, head=head, test_source=test_source,
            samples={s: dict(Counter(rows[s][int(i)]["source"] for i in inds))
                     for s, inds in subsets.items()},
            subset_sha256={s: common.json_digest([rows[s][int(i)]["sha256"] for i in inds])
                           for s, inds in subsets.items()}))
    code = {str(p.relative_to(ROOT)): common.file_digest(p)
            for p in sorted((ROOT / "face_detection").glob("*.py"))}
    code[str(Path(__file__).relative_to(ROOT))] = common.file_digest(Path(__file__))
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                         capture_output=True, check=False)
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        groups=groups, seeds=[0, 1, 2], selection_seed=selection_seed,
        epochs=100, batch_size=256, hidden_dim=256, lr=1e-3, weight_decay=1e-4,
        optimizer="AdamW", loss="BCEWithLogitsLoss", augmentation="mixed3",
        train_conditions=list(common.TRAIN_CONDITIONS),
        validation_conditions=list(common.MODEL_SELECT_CONDITIONS),
        test_conditions=list(common.TEST_CONDITIONS),
        selection="pooled validation ACC; ties lower FPR, then earlier epoch",
        train_class_balance="fixed real subset to match fake count; unchanged across heads/seeds",
        threshold_selected_on_test=False, new_random_head=True, frozen_backbone=True,
        data_root=str(args.data_root), feature_root=str(args.feature_root),
        weights_dir=str(args.weights_dir), backbone_sha256=common.backbone_digest(),
        manifests={s: common.file_digest(args.data_root / f"{s}.csv") for s in rows},
        feature_cache=cache, code_sha256=code,
        base_git_commit=git.stdout.strip() if git.returncode == 0 else None,
        runtime=dict(python=sys.version, torch=str(torch.__version__), platform=platform.platform(),
                     machine=platform.machine(), training_device=device, threads=args.threads,
                     cuda_available=torch.cuda.is_available(), mps_available=torch.backends.mps.is_available()),
        scope="Six configurations / 18 independent fits; main test only. No RINE or external tests.")
    if args.multilayer:
        protocol.update(scope="Six multilayer configurations / 18 independent fits; main test only.",
                        representation=common.multilayer_representation(),
                        loss={"multi_mlp": "BCE mean", "rine": "(BCE sum + weight * SupCon mean) / batch"},
                        rine=dict(contrast_weight=RINE_CONTRAST_WEIGHT, temperature=RINE_TEMPERATURE,
                                  projection_depth=RINE_PROJECTION_DEPTH))
    args.out_root.mkdir(parents=True, exist_ok=True)
    common.atomic_json(args.out_root / "protocol.json", protocol)
    shared = ["--data-root", str(args.data_root), "--feature-root", str(args.feature_root),
              "--weights-dir", str(args.weights_dir), "--threads", str(args.threads)]
    started = time.monotonic()
    commands = []

    def run(module, options):
        command = [sys.executable, "-u", "-m", module, *shared, *options]
        # Summarize has no dataset/weight options.
        if module.endswith("summarize"):
            command = [sys.executable, "-u", "-m", module, *options]
        print("RUN " + json.dumps(command, ensure_ascii=False), flush=True)
        with (args.out_root / "commands.jsonl").open("a", encoding="utf8") as file:
            file.write(json.dumps(command, ensure_ascii=False) + "\n")
        with (args.out_root / "run.log").open("a", encoding="utf8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            status = process.wait()
        commands.append(dict(module=module, returncode=status))
        common.atomic_json(args.out_root / "status.json", dict(
            commands=commands, elapsed_seconds=time.monotonic()-started, complete=False))
        if status:
            raise RuntimeError(f"Command failed ({status}); see run.log")

    # Complete all fits before inspecting any test output.
    for number, task, head, _ in group_specs:
        print(f"TRAIN GROUP {number}", flush=True)
        run("face_detection.train", ["--head", head, "--task", task,
            "--out-root", str(args.out_root / "runs"), "--seeds", "0", "1", "2",
            "--head-device", device])
    for number, task, head, test_source in group_specs:
        for seed in (0, 1, 2):
            directory = args.out_root / "runs" / task / head / "mixed3" / f"seed{seed}"
            print(f"EVALUATE GROUP {number} SEED {seed}", flush=True)
            run("face_detection.evaluate", ["--checkpoint", str(directory / "head.pt"),
                "--test-source", test_source, "--out-root", str(directory / "evaluation")])
    run("face_detection.summarize", ["--run-root", str(args.out_root / "runs"),
                                    "--output", str(args.out_root / "metrics_summary.csv")])
    common.atomic_json(args.out_root / "status.json", dict(
        commands=commands, elapsed_seconds=time.monotonic()-started, complete=True,
        protocol_sha256=common.file_digest(args.out_root / "protocol.json")))
    print("Completed six groups / 18 fits and eight-condition tests.", flush=True)


if __name__ == "__main__":
    main()
