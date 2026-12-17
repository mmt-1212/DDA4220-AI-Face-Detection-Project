"""One positive-label convention: fake=1, larger score=more likely fake."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def binary_metrics(labels, scores, threshold):
    y = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or y.shape != scores.shape or not len(y):
        raise ValueError("Nonempty matching label/score arrays required")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Binary labels and finite scores required")
    if np.isnan(threshold):
        raise ValueError("Threshold cannot be NaN")
    prediction = scores >= threshold
    positive, negative = y == 1, y == 0
    tp = int(np.sum(prediction & positive))
    tn = int(np.sum(~prediction & negative))
    fp = int(np.sum(prediction & negative))
    fn = int(np.sum(~prediction & positive))
    nr, nf = int(negative.sum()), int(positive.sum())
    tpr = tp/nf if nf else float("nan")
    fpr = fp/nr if nr else float("nan")
    two_classes = bool(nr and nf)
    auc = float(roc_auc_score(y, scores)) if two_classes else float("nan")
    ap = float(average_precision_score(y, scores)) if two_classes else float("nan")
    eer = float("nan")
    if two_classes:
        xs, ys, _ = roc_curve(y, scores, drop_intermediate=False)
        difference = xs - (1-ys)
        j = int(np.flatnonzero(difference >= 0)[0])
        if j == 0:
            eer = float(xs[0])
        else:
            weight = -difference[j-1] / (difference[j]-difference[j-1])
            eer = float(xs[j-1] + weight*(xs[j]-xs[j-1]))
    return dict(n_real=nr, n_fake=nf, acc=(tp+tn)/len(y), ap=ap, roc_auc=auc,
                balanced_accuracy=(tpr+1-fpr)/2 if two_classes else float("nan"),
                tpr=tpr, fpr=fpr, eer=eer, tp=tp, tn=tn, fp=fp, fn=fn)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write")
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if isinstance(value, float) and not np.isfinite(value)
                                    else value) for key, value in row.items()})
