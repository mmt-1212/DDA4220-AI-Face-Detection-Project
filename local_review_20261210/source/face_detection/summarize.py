"""Aggregate independent seeds, never average their predictions into an ensemble."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    keys = ("model", "task", "augmentation", "training_config_sha256", "test_source",
            "dataset_manifest_sha256", "condition")
    metrics = ("acc", "ap", "roc_auc", "balanced_accuracy", "tpr", "fpr", "eer")
    groups = defaultdict(dict)
    for file in sorted(args.run_root.rglob("metrics_per_seed.csv")):
        with file.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                group = tuple(row[key] for key in keys)
                if row["seed"] in groups[group]:
                    raise ValueError(f"Duplicate seed for {group}: {file}")
                groups[group][row["seed"]] = row
    output = []
    for group, seeds in sorted(groups.items()):
        rows = list(seeds.values())
        if len({(r["n_real"], r["n_fake"]) for r in rows}) != 1:
            raise ValueError("Seed sample counts differ")
        row = dict(zip(keys, group), n_seeds=len(rows), n_real=rows[0]["n_real"], n_fake=rows[0]["n_fake"])
        for key in metrics:
            values = [float(r[key]) for r in rows if r[key] != ""]
            row[f"{key}_mean"] = float(np.mean(values)) if values else float("nan")
            row[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
        output.append(row)
    write_csv(args.output, output)
    print(f"{len(output)} groups -> {args.output}")


if __name__ == "__main__":
    main()
