"""Source filters applied before any training or validation selection."""
import numpy as np


TASKS = ("both", "stargan", "vqgan")


def source_kind(value):
    value = value.casefold().strip()
    return {"stargan": "stargan", "vqgan": "vqgan",
            "taming_transformer_vqgan": "vqgan"}.get(value, value)


def task_indices(rows, task, split, selection_seed=20261201):
    if task not in TASKS or split not in ("train", "val"):
        raise ValueError("Expected a supported training task and train/val split")
    labels = np.array([int(r["Target"]) for r in rows])
    kinds = np.array([source_kind(r["source"]) for r in rows])
    allowed = {"stargan", "vqgan"} if task == "both" else {task}
    fake = np.flatnonzero((labels == 1) & np.isin(kinds, list(allowed)))
    real = np.flatnonzero(labels == 0)
    if not len(real) or not len(fake):
        raise ValueError(f"{split}/{task}: both real and allowed fake images required")
    if task == "both" and not allowed.issubset(set(kinds[fake])):
        raise ValueError(f"{split}: both StarGAN and VQGAN are required for task=both")
    if split == "train":
        # Fixed selection RNG is shared by heads and training seeds.
        rng = np.random.default_rng(selection_seed)
        count = min(len(real), len(fake))
        real = rng.choice(real, count, replace=False)
        fake = rng.choice(fake, count, replace=False)
    return np.sort(np.r_[real, fake])


def test_indices(rows, source="all"):
    if source == "all":
        return np.arange(len(rows))
    if source not in ("stargan", "vqgan"):
        raise ValueError("test-source must be all, stargan or vqgan")
    return np.array([i for i, r in enumerate(rows)
                     if r["Target"] == "0" or source_kind(r["source"]) == source])


def check_disjoint(splits):
    """Exact images and supplied source groups must not span splits."""
    images, groups = {}, {}
    for split, rows in splits.items():
        for row in rows:
            digest = row["sha256"]
            if digest in images and images[digest] != split:
                raise ValueError(f"Image shared between {images[digest]} and {split}")
            images[digest] = split
            group = row.get("source_group_id", "")
            if group:
                if group in groups and groups[group] != split:
                    raise ValueError(f"Source group shared between {groups[group]} and {split}")
                groups[group] = split
