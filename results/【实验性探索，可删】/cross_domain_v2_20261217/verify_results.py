"""Check the released v2 aggregates using only Python's standard library."""
import csv
import math
import statistics as stats
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIRECTIONS = {"stargan": "vqgan", "vqgan": "stargan"}
ARMS = ("E0", "E1", "E2", "E3")
SEEDS = ("0", "1", "2")
HEADS = ("final_raw", "layer19", "fusion")
VIEWS = ("O", "U")
REALS = {"imdb": 2000, "ffhq": 500, "celeba": 1000}
FAKES = {"stargan": 1000, "vqgan": 1000, "sd15": 500, "palette": 500}
RATES = ("FPR", "TPR", "AUC", "accuracy", "balanced_accuracy")
GROUP = "direction view experiment head real_source fake_source"


def indexed(filename, columns):
    rows = {}
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in columns.split())
            assert key not in rows, (filename, key)
            rows[key] = row
    return rows


def match(actual, expected, tol=1e-7):
    assert math.isclose(float(actual), expected, abs_tol=tol, rel_tol=0), (actual, expected)


def check():
    cal = indexed("calibration.csv", "direction experiment seed head")
    assert set(cal) == set(product(DIRECTIONS, ARMS, SEEDS, HEADS))
    for row in cal.values():
        assert row["calibration_view"] == "O" and int(row["validation_n_per_view"]) == 1000
        for view in ("original", "jpeg80", "resize50"):
            count = int(row[view + "_fp"])
            assert 0 <= count <= 10
            match(row[view + "_fpr"], count / 1000)
    rates = {}
    summaries = {}
    for prefix in ("", "optional_palette_"):
        rows = indexed(prefix + "metrics.csv", GROUP + " seed")
        summary = indexed(prefix + "summary_pct.csv", GROUP)
        expected = set()
        for d, opposite in DIRECTIONS.items():
            fakes = ("palette",) if prefix else (opposite, "sd15")
            for v, a, h, r, f in product(VIEWS, ARMS, HEADS, REALS, fakes):
                g = (d, v, a, h, r, f)
                expected.add(g)
                for s in SEEDS:
                    row = rows[g + (s,)]
                    nr, nf, fp, tp, tn, fn = (
                        int(row[k]) for k in ("n_real", "n_fake", "FP", "TP", "TN", "FN")
                    )
                    assert nr == REALS[r] == fp + tn and nf == FAKES[f] == tp + fn
                    assert min(fp, tn, fn, tp) >= 0
                    match(row["threshold"], float(cal[d, a, s, h]["threshold"]), 1e-12)
                    match(row["FPR"], fp / nr, 1e-12)
                    match(row["TPR"], tp / nf, 1e-12)
                    match(row["accuracy"], (tp + tn) / (nr + nf), 1e-12)
                    match(row["balanced_accuracy"], (tp / nf + tn / nr) / 2, 1e-12)
                    assert 0 <= float(row["AUC"]) <= 1
                    for source, count in ((r, fp), (f, tp)):
                        key = d, v, a, h, source, s
                        assert rates.setdefault(key, count) == count, key
                for rate in RATES:
                    vals = [100 * float(rows[g + (s,)][rate]) for s in SEEDS]
                    match(summary[g][rate], stats.mean(vals))
                    match(summary[g][rate + "_sd"], stats.stdev(vals))
                    summaries[g, rate] = vals
        assert expected == set(summary) and len(rows) == 3 * len(expected)
        if not prefix:
            main = summary
    for name, col, accepted in (("fusion_main_pct.csv", 3, {"fusion"}),
                                ("head_comparison_pct.csv", 2, {"E0", "E3"})):
        sub = indexed(name, GROUP)
        assert sub == {k: r for k, r in main.items() if k[col] in accepted}
    source = indexed("by_source_pct.csv", "direction view experiment head source")
    assert len(source) == 240
    for key, row in source.items():
        n = (REALS | FAKES)[key[-1]]
        assert key[-1] != "palette"
        vals = [100 * rates[key + (s,)] / n for s in SEEDS]
        match(row["mean"], stats.mean(vals))
        match(row["sd"], stats.stdev(vals))
        for s, val in zip(SEEDS, vals):
            match(row["seed_" + s], val)
    contrasts = indexed("contrasts_pp.csv", "direction view head real_source fake_source metric contrast")
    assert len(contrasts) == 1080
    for (d, v, h, r, f, metric, name), row in contrasts.items():
        assert metric in {"FPR", "TPR", "AUC"} and f in {DIRECTIONS[d], "sd15"}
        columns = [summaries[(d, v, a, h, r, f), metric] for a in ARMS]
        vals = []
        for s, (a, b, c, e) in zip(SEEDS, zip(*columns)):
            delta = {"E1-E0": b-a, "E3-E2": e-c, "E2-E0": c-a,
                     "E3-E1": e-b, "interaction": (e-c)-(b-a)}[name]
            match(row["seed_" + s], delta)
            vals.append(delta)
        match(row["mean_pp"], stats.mean(vals))
        match(row["sd_pp"], stats.stdev(vals))
    print("OK: 72 calibrations, 864 main rows, 432 Palette rows, 1080 paired contrasts.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation.")
    check()
