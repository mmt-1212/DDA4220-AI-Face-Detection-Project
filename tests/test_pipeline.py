"""Regression checks for cache provenance and bounded extraction; no CLIP weights needed."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from face_detection import common, extract_features


class TinyBackbone(torch.nn.Module):
    def encode_image(self, inputs):
        return inputs.mean(dim=(2, 3)).repeat(1, 256)


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="dda4220_regression_")
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.rows = []
        for i in range(4):
            path = self.data / f"{i}.png"
            Image.new("RGB", (32, 32), (30 + i*30, 70, 90)).save(path)
            self.rows.append(dict(path=path.name, sha256=common.file_digest(path),
                                  Target=str(i % 2), source="real" if i % 2 == 0 else "fake"))
        self.write_rows(self.rows)
        self.patches = [
            patch.object(common, "SHARD_SIZE", 2),
            patch.object(common, "backbone_digest", return_value="test-backbone"),
            patch.object(common, "load_backbone", return_value=(TinyBackbone(), 224)),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def write_rows(self, rows):
        with (self.data / "train.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def extract(self, out, extra=()):
        argv = ["extract_features.py", "--data-root", str(self.data), "--out-root", str(out),
                "--device", "cpu", "--threads", "1", "--pairs", "train/original", *extra]
        with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
            extract_features.main()

    def test_limit_does_not_round_up_to_shard(self):
        self.extract(self.root / "limit", ["--limit", "1"])
        path = self.root / "limit/features_trial/limit_1/train__original__0000.npy"
        self.assertEqual(np.load(path).shape, (1, 768))

    def test_reorder_rejected_before_relabelling_old_features(self):
        out = self.root / "out"
        self.extract(out)
        meta = out / "features/train__original.ids.json"
        previous = meta.read_bytes()
        self.write_rows([self.rows[1], self.rows[0], *self.rows[2:]])
        with self.assertRaisesRegex(RuntimeError, "Cache identity changed"):
            self.extract(out)
        self.assertEqual(meta.read_bytes(), previous)
        with self.assertRaisesRegex(RuntimeError, "changed"):
            common.load_features(out, self.data, "train", "original")

    def test_resume_and_interrupted_commit(self):
        out = self.root / "out"
        self.extract(out)
        path = out / "features/train__original__0000.npy"
        previous = path.read_bytes()
        self.extract(out)
        self.assertEqual(previous, path.read_bytes())
        path.with_suffix(".done.json").unlink()
        self.extract(out)
        self.assertTrue(path.with_suffix(".done.json").exists())
        self.assertEqual(common.load_features(out, self.data, "train", "original").shape, (4, 768))

    def test_changed_backbone_processing_or_label_rejected(self):
        out = self.root / "out"
        self.extract(out)
        with patch.object(common, "backbone_digest", return_value="different"):
            with self.assertRaises(RuntimeError):
                self.extract(out)
        config = common.processing_config()
        with patch.object(common, "processing_config", return_value=dict(config, n_px=225)):
            with self.assertRaises(RuntimeError):
                self.extract(out)
        changed = [dict(r) for r in self.rows]
        changed[0]["Target"] = "1"
        self.write_rows(changed)
        with self.assertRaises(RuntimeError):
            self.extract(out)

    def test_corrupt_shard_and_changed_image_rejected(self):
        out = self.root / "out"
        self.extract(out)
        Image.new("RGB", (32, 32), (240, 0, 0)).save(self.data / "0.png")
        with self.assertRaisesRegex(RuntimeError, "Image SHA-256"):
            self.extract(out)
        path = out / "features/train__original__0000.npy"
        path.write_bytes(path.read_bytes() + b"corruption")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            common.load_features(out, self.data, "train", "original")

    def test_metrics_ties_and_missing_class(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([.2, .8, .5, .5])
        threshold, acc, tpr, fpr = common.best_threshold(y, scores)
        self.assertEqual(common.rates_at(y, scores, threshold), (acc, tpr, fpr))
        self.assertTrue(np.isnan(common.rates_at([1, 1], [.5, .6], .4)[2]))




import itertools
import unittest

import numpy as np

from face_detection import common
from face_detection.metrics import binary_metrics


class MetricTests(unittest.TestCase):
    def test_accuracy_and_balanced_accuracy_with_imbalance(self):
        result = binary_metrics([0, 0, 1], [0, 0, 0], 1)
        self.assertAlmostEqual(result["acc"], 2/3)
        self.assertAlmostEqual(result["balanced_accuracy"], .5)
        self.assertEqual((result["tp"], result["tn"], result["fp"], result["fn"]), (0, 2, 0, 1))

    def test_perfect_and_tied_rankings(self):
        result = binary_metrics([0, 1, 0, 1], [-3, 2, -1, 3], 0)
        for key in ["acc", "ap", "roc_auc", "balanced_accuracy", "tpr"]:
            self.assertEqual(result[key], 1)
        self.assertEqual(result["eer"], 0)
        tied = binary_metrics([0, 1], [.5, .5], .5)
        self.assertEqual(tied["roc_auc"], .5)
        self.assertAlmostEqual(tied["eer"], .5)

    def test_missing_class_and_invalid_inputs(self):
        result = binary_metrics([0, 0], [.1, .2], .5)
        self.assertTrue(np.isnan(result["roc_auc"]))
        self.assertTrue(np.isnan(result["ap"]))
        for y, scores in [([], []), ([0, 2], [.1, .2]), ([0, 1], [.1, np.nan])]:
            with self.assertRaises(ValueError):
                binary_metrics(y, scores, .5)

    def test_fast_threshold_matches_exhaustive_search_with_ties(self):
        scores = np.array([-.5, -.5, .25, .25, .9])
        unique = np.unique(scores)
        candidates = np.r_[np.nextafter(unique[0], -np.inf),
                           unique[:-1]/2+unique[1:]/2,
                           np.nextafter(unique[-1], np.inf)]
        for labels in itertools.product([0, 1], repeat=len(scores)):
            if len(set(labels)) < 2:
                continue
            expected = max(candidates, key=lambda threshold: (
                common.rates_at(labels, scores, threshold)[0],
                -common.rates_at(labels, scores, threshold)[2], threshold))
            threshold, accuracy, _, _ = common.best_threshold(labels, scores)
            self.assertEqual(threshold, expected)
            self.assertEqual(accuracy, common.rates_at(labels, scores, expected)[0])

    def test_adjacent_float_midpoint(self):
        scores = np.array([1., np.nextafter(1., np.inf)])
        threshold, accuracy, _, _ = common.best_threshold([0, 1], scores)
        self.assertEqual(accuracy, 1)
        self.assertEqual(common.rates_at([0, 1], scores, threshold)[0], 1)


import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from face_detection import common, evaluate, extract_features, summarize, train
from face_detection.models import build_head
from face_detection.tasks import check_disjoint, task_indices


def invoke(module, arguments):
    with patch("sys.argv", [module.__name__, *map(str, arguments)]), contextlib.redirect_stdout(io.StringIO()):
        module.main()


class TinyBackbone(torch.nn.Module):
    def encode_image(self, images):
        return images.mean(dim=(2, 3)).repeat(1, 256)


class TrainingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="dda4220_shared_code_")
        cls.root = Path(cls.temp.name)
        cls.data = cls.root / "data"
        cls.cache = cls.root / "cache"
        cls.runs = cls.root / "runs"
        cls.data.mkdir()
        cls.manifests = {}
        rng = np.random.default_rng(6)
        for split in ("train", "val", "test"):
            rows = []
            for i in range(8):
                filename = f"{split}_{i}.png"
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(cls.data / filename)
                source = "imdb_wiki" if i < 4 else "STARGAN" if i < 6 else "taming_transformer_VQGAN"
                rows.append(dict(path=filename, Target=str(int(i >= 4)), source=source,
                                 sha256=common.file_digest(cls.data / filename),
                                 source_group_id=f"{split}-group-{i}"))
            with (cls.data / f"{split}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            cls.manifests[split] = rows
        cls.patches = [patch.object(common, "backbone_digest", return_value="synthetic-backbone"),
                       patch.object(common, "load_backbone", return_value=(TinyBackbone(), 224)),
                       patch.object(common, "SHARD_SIZE", 3)]
        for item in cls.patches:
            item.start()
        invoke(extract_features, ["--data-root", cls.data, "--out-root", cls.cache,
                                  "--device", "cpu", "--threads", 1])

    @classmethod
    def tearDownClass(cls):
        for item in reversed(cls.patches):
            item.stop()
        cls.temp.cleanup()

    def train(self, head="mlp", task="both", seeds=(0,)):
        output = self.runs / self._testMethodName
        invoke(train, ["--data-root", self.data, "--feature-root", self.cache,
                       "--out-root", output, "--head", head, "--task", task,
                       "--epochs", 2, "--batch-size", 4, "--threads", 1,
                       "--seeds", *seeds])
        return output / task / head / "mixed3"

    def test_linear_and_mlp_checkpoint_round_trip(self):
        for name in ("linear", "mlp"):
            directory = self.train(name)
            path = directory / "seed0/head.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            head = build_head(name)
            head.load_state_dict(checkpoint["state"])
            output = self.root / f"evaluation_{name}"
            invoke(evaluate, ["--checkpoint", path, "--data-root", self.data,
                              "--feature-root", self.cache, "--out-root", output,
                              "--conditions", "original", "webp80", "--threads", 1])
            with (output / "metrics_per_seed.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(int(r["n_real"]) == 4 and int(r["n_fake"]) == 4 for r in rows))
            with (output / "predictions.csv").open() as handle:
                predictions = list(csv.DictReader(handle))
            self.assertEqual(len(predictions), 16)
            for metric in rows:
                items = [r for r in predictions if r["condition"] == metric["condition"]]
                accuracy = np.mean([r["y_true"] == r["y_pred"] for r in items])
                self.assertAlmostEqual(accuracy, float(metric["acc"]))

    def test_source_exclusion_in_training_and_validation(self):
        directory = self.train(task="stargan")
        checkpoint = torch.load(directory / "seed0/head.pt", weights_only=True)
        for split in ("train", "val"):
            excluded = {r["sha256"] for r in self.manifests[split]
                        if r["source"] == "taming_transformer_VQGAN"}
            self.assertFalse(excluded & set(checkpoint[f"{split}_hashes"]))
        self.assertEqual(len(checkpoint["train_hashes"]), 4)
        first = task_indices(self.manifests["train"], "stargan", "train")
        second = task_indices(self.manifests["train"], "stargan", "train")
        np.testing.assert_array_equal(first, second)

    def test_test_only_external_manifest_and_overlap_guard(self):
        checkpoint = self.train() / "seed0/head.pt"
        external = self.root / "external"
        external.mkdir()
        # Same independent test set, moved to an external test-only directory.
        import shutil
        shutil.copy2(self.data / "test.csv", external / "test.csv")
        for row in self.manifests["test"]:
            shutil.copy2(self.data / row["path"], external / row["path"])
        cache = self.root / "external_cache"
        invoke(extract_features, ["--data-root", external, "--out-root", cache,
                                  "--pairs", "test/original", "--device", "cpu", "--threads", 1])
        invoke(evaluate, ["--data-root", external, "--feature-root", cache,
                          "--checkpoint", checkpoint, "--out-root", self.root / "external_eval",
                          "--conditions", "original", "--threads", 1])
        shutil.copy2(self.data / "train.csv", external / "test.csv")
        with self.assertRaisesRegex(ValueError, "overlap"):
            invoke(evaluate, ["--data-root", external, "--feature-root", cache,
                              "--checkpoint", checkpoint, "--out-root", self.root / "bad_eval",
                              "--conditions", "original", "--threads", 1])

    def test_seed_aggregation_and_no_overwrite(self):
        directory = self.train(seeds=(0, 1))
        for seed in (0, 1):
            invoke(evaluate, ["--checkpoint", directory / f"seed{seed}/head.pt",
                              "--data-root", self.data, "--feature-root", self.cache,
                              "--out-root", self.root / f"aggregation/seed{seed}",
                              "--conditions", "original", "--threads", 1])
        target = self.root / "summary.csv"
        invoke(summarize, ["--run-root", self.root / "aggregation", "--output", target])
        with target.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n_seeds"], "2")
        self.assertNotEqual(rows[0]["acc_std"], "")
        with self.assertRaises(FileExistsError):
            self.train(seeds=(0, 1))

    def test_group_overlap_rejected(self):
        rows = {name: [dict(r) for r in value] for name, value in self.manifests.items()}
        rows["test"][0]["source_group_id"] = rows["train"][0]["source_group_id"]
        with self.assertRaisesRegex(ValueError, "Source group"):
            check_disjoint(rows)


if __name__ == "__main__":
    unittest.main()
