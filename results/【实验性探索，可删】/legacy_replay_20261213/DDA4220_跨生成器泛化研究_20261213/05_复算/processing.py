"""Compare fixed operating points with the same model on original images."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
with (root / "operating.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
index = {(r["task"], r["model"], r["rule"], r["seed"]): r for r in rows if r["condition"] == "original"}
out = []
for r in rows:
    key = tuple(r[k] for k in ("task", "model", "rule", "seed"))
    base = index[key]
    assert float(r["cut"]) == float(base["cut"])
    record = {k: r[k] for k in ("task", "model", "rule", "seed", "condition")}
    for metric in ("acc", "fnr", "fpr", "ba"):
        def value(row):
            return 1 - float(row["tpr"]) if metric == "fnr" else float(row[metric])
        record[metric] = value(r)
        record["delta_" + metric + "_pp"] = 100 * (value(r) - value(base))
    out.append(record)
assert len(out) == 8 * len(index)
with (root / "processing.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
for task in ("stargan", "vqgan"):
    chosen = [r for r in out if r["model"] == "epoch100" and r["rule"] == "validation_real_fpr_1pct" and r["task"] == task]
    assert len(chosen) == 24
    for cond in dict.fromkeys(r["condition"] for r in chosen):
        group = [r for r in chosen if r["condition"] == cond]
        assert len({r["seed"] for r in group}) == 3
        print(task, cond, *(round(mean(r[k] for r in group), 3) for k in ("acc", "delta_acc_pp", "delta_fnr_pp", "delta_fpr_pp")))
