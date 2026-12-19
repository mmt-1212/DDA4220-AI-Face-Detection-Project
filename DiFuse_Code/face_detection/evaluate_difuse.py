"""Calibrate DiFuse on real validation faces and test on the other generator."""
import argparse
import numpy as np
import torch

from . import common
from .metrics import binary_metrics, write_csv
from .models import build_head
from .tasks import check_disjoint, test_indices
from .train_difuse import OUT, CONDITIONS, features, run_directory, score, transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["stargan", "vqgan"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = {s: common.read_rows(common.DATA_ROOT, s) for s in ("train", "val", "test")}
    check_disjoint(rows)
    models = []
    for rep, norm in [("final_768", "raw"), ("single19", "unit18")]:
        path = run_directory(args.task, rep, norm, args.seed) / "epoch100.pt"
        cp = torch.load(path, map_location="cpu", weights_only=True)
        if cp["backbone_sha256"] != common.backbone_digest():
            raise ValueError("Backbone differs from training")
        for split in ("train", "val"):
            if cp[split+"_hashes"] != [rows[split][i]["sha256"] for i in cp[split+"_indices"]]:
                raise ValueError("Training or validation manifest changed")
        head = build_head("mlp", cp["input_dim"], cp["hidden_dim"])
        head.load_state_dict(cp["state"])
        models.append((rep, norm, head.eval()))

    def logits(split, view, idx):
        return np.stack([score(head, torch.from_numpy(transform(features(split, view, rep)[idx], norm)))
                         for rep, norm, head in models])

    real = np.array([r["Target"] == "0" for r in rows["val"]])
    val = np.stack([logits("val", c, real) for c in CONDITIONS], axis=1)
    lo, med, hi = np.percentile(val, [25, 50, 75], axis=(1, 2))
    iqr = hi - lo
    if np.any(iqr <= 0):
        raise ValueError("Each branch needs a positive validation IQR")
    fused = ((val - med[:, None, None]) / iqr[:, None, None]).mean(0)
    cutoff = np.nextafter(np.sort(fused, axis=1)[:, -(real.sum() // 100 + 1)].max(), np.inf)
    dest = OUT / "evaluation" / args.task / f"seed{args.seed}"
    dest.mkdir(parents=True, exist_ok=True)
    common.atomic_json(dest / "calibration.json", dict(median=med.tolist(), iqr=iqr.tolist(), threshold=float(cutoff)))
    target = "vqgan" if args.task == "stargan" else "stargan"
    idx = test_indices(rows["test"], target)
    labels = np.array([int(rows["test"][i]["Target"]) for i in idx])
    results = []
    for view in common.TEST_CONDITIONS:
        z = logits("test", view, idx)
        scores = ((z - med[:, None]) / iqr[:, None]).mean(0)
        results.append(dict(condition=view, **binary_metrics(labels, scores, cutoff)))
    write_csv(dest / "metrics.csv", results)
    print(dest)


if __name__ == "__main__":
    main()
