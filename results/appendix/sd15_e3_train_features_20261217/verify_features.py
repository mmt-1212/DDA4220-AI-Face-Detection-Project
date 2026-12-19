"""Verify all three SD1.5 banks and their separation from the existing test set."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VIEWS = ("original", "jpeg80", "resize50")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        assert digest(ROOT / name) == expected, name
    proof = json.loads((ROOT / "verification.json").read_text(encoding="utf-8"))
    assert proof["extractor_sha256"] == digest(ROOT / "extract_sd15.py")
    train = read_csv(ROOT / "train_index.csv")
    ordered_ids = []
    for i, row in enumerate(train):
        assert row["source"] == "sd15" and row["label"] == "1"
        assert row["bank_row"] == row["sd15_row"] == str(i)
        assert re.fullmatch(r"[a-f0-9]{64}", row["sha256"])
        assert row["image_id"] == "sd15_" + row["sha256"][:20]
        ordered_ids.append(row["image_id"])
    prior_row = [int(row["old_manifest_row"]) for row in train]
    assert prior_row == sorted(set(prior_row))
    assert len(train) == len(set(ordered_ids)) == 1500 == proof["number_training_images"]
    test = read_csv(ROOT.parent / "cross_domain_v2_20261217/replay/indices/test.csv")
    published = {r["sha256"] for r in test if r["source"] == "sd15"}
    assert len(published) == 500 == proof["number_confirmed_test_images"]
    assert hashlib.sha256("".join(sorted(published)).encode()).hexdigest() == (
        proof["sorted_published_test_hashes_sha256"]
    )
    assert not published.intersection(row["sha256"] for row in train)
    for view in VIEWS:
        with np.load(ROOT / f"train_{view}.npz", allow_pickle=False) as data:
            assert set(data.files) == {"image_id", "label", "sd15", "final_raw", "layer19_raw"}
            np.testing.assert_array_equal(data["image_id"].astype(str), ordered_ids)
            np.testing.assert_array_equal(data["label"], np.ones(1500, dtype=np.uint8))
            np.testing.assert_array_equal(data["sd15"], np.arange(1500, dtype=np.int32))
            assert data["label"].dtype == np.uint8 and data["sd15"].dtype == np.int32
            for key, dim in (("final_raw", 768), ("layer19_raw", 1024)):
                features = data[key]
                assert features.shape == (1500, dim) and features.dtype == np.float16
                assert np.isfinite(features).all()
                actual = hashlib.sha256(features.tobytes()).hexdigest()
                assert actual == proof["array_sha256_by_view"][view][key]
    print("Verified three aligned float16 feature banks, 1500 training images, and zero SHA-256 overlap with the 500 test images.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
