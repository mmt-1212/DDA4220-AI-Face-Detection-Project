"""Shared CLIP preprocessing, feature caching and evaluation utilities."""
import csv
import hashlib
import inspect
import json
import math
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torchvision
from .clip_layers import FEATURE_SHAPE as MULTILAYER_SHAPE
from PIL import Image, __version__ as PILLOW_VERSION
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

# Paths
WORKSPACE = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DDA4220_DATA_ROOT", WORKSPACE / "data/main"))
WEIGHTS_DIR = Path(os.environ.get(
    "DDA4220_WEIGHTS_DIR", WORKSPACE / "weights"))
OUT_ROOT = Path(os.environ.get("DDA4220_OUT_ROOT", WORKSPACE / "outputs/cache"))

BACKBONE = WEIGHTS_DIR / "ViT-L-14.pt"
FC_ORIG = WEIGHTS_DIR / "fc_weights.pth"


def configure_weights(directory):
    """Set the directory containing the CLIP and UnivFD weights."""
    global WEIGHTS_DIR, BACKBONE, FC_ORIG
    if directory:
        WEIGHTS_DIR = Path(directory).expanduser().resolve()
        BACKBONE = WEIGHTS_DIR / "ViT-L-14.pt"
        FC_ORIG = WEIGHTS_DIR / "fc_weights.pth"


def select_device(requested="auto"):
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Run in a Mac terminal with GPU access. "
                           "To use the CPU, pass --device cpu.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. On an Apple GPU, use --device mps or auto.")
    return requested

# Fixed evaluation protocol
TEST_CONDITIONS = ("original", "jpeg90", "jpeg80", "jpeg70", "jpeg60",
                   "resize50", "webp80", "resize50_jpeg70")
TRAIN_CONDITIONS = ("original", "jpeg80", "resize50")
# Only these views contribute to checkpoint selection.
MODEL_SELECT_CONDITIONS = ("original", "jpeg80", "resize50")
# Image transformations held out during training.
UNSEEN_COMMON = ("jpeg90", "jpeg70", "jpeg60", "webp80", "resize50_jpeg70")

ALL_PAIRS = ([("train", c) for c in TRAIN_CONDITIONS]
             + [(s, c) for s in ("val", "test") for c in TEST_CONDITIONS])

SHARD_SIZE = 512
SEEDS = (0, 1, 2)
HP = dict(lr=1e-3, weight_decay=1e-4, batch_size=256, epochs=100)


# Image transforms
def process(image, condition):
    if condition not in TEST_CONDITIONS:
        raise ValueError(f"Unknown processing condition: {condition}")
    if condition.startswith("resize50"):
        w, h = image.size
        image = image.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BICUBIC)
        if condition == "resize50":
            return image
        condition = "jpeg70"
    if condition == "original":
        return image
    codec, quality = ("JPEG", int(condition[4:])) if condition.startswith("jpeg") else ("WEBP", 80)
    with BytesIO() as buffer:
        image.save(buffer, format=codec, quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def read_rows(data_root, split):
    with (Path(data_root) / f"{split}.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r.get("Target") not in {"0", "1"} for r in rows):
        raise ValueError(f"{split}: empty manifest or invalid Target")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError(f"{split}: duplicate image SHA-256")
    return rows


# Backbone loading
def _to_rgb(image):
    return image.convert("RGB")


def build_preprocess(n_px=224):
    """Match the preprocessing and normalization used by OpenAI CLIP ViT-L/14."""
    return Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        _to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])


def _const_value(node):
    """Read a TorchScript constant if available."""
    try:
        return node.output().toIValue()
    except Exception:
        return None


def load_backbone(device="cpu"):
    """Load the OpenAI CLIP TorchScript model and patch device and dtype constants."""
    device = str(device)
    model = torch.jit.load(str(BACKBONE), map_location="cpu").eval()

    # Replace hard-coded CUDA devices in the graph.
    device_holder = torch.jit.trace(lambda: torch.ones([]).to(torch.device(device)),
                                    example_inputs=[])
    device_node = [n for n in device_holder.graph.findAllNodes("prim::Constant")
                   if "Device" in repr(n)][-1]

    def patch_device(module):
        try:
            graphs = [module.graph] if hasattr(module, "graph") else []
        except RuntimeError:
            graphs = []
        if hasattr(module, "forward1"):
            graphs.append(module.forward1.graph)
        for graph in graphs:
            for node in graph.findAllNodes("prim::Constant"):
                v = _const_value(node)
                if isinstance(v, torch.device) and str(v).startswith("cuda"):
                    node.copyAttributes(device_node)

    model.apply(patch_device)
    patch_device(model.encode_image)

    # Replace FP16 (5) casts with FP32 (6).
    float_holder = torch.jit.trace(lambda: torch.ones([]).float(), example_inputs=[])
    float_node = list(float_holder.graph.findNode("aten::to").inputs())[1].node()

    def patch_float(module):
        try:
            graphs = [module.graph] if hasattr(module, "graph") else []
        except RuntimeError:
            graphs = []
        if hasattr(module, "forward1"):
            graphs.append(module.forward1.graph)
        for graph in graphs:
            for node in graph.findAllNodes("aten::to"):
                inputs = list(node.inputs())
                for i in range(1, min(3, len(inputs))):
                    v = _const_value(inputs[i].node())
                    if v == 5:
                        inputs[i].node().copyAttributes(float_node)

    model.apply(patch_float)
    patch_float(model.encode_image)
    model.float()

    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, int(model.input_resolution.item())


def load_original_head():
    """Load the released UnivFD linear weights and bias."""
    sd = torch.load(FC_ORIG, map_location="cpu", weights_only=True)
    return sd["weight"].float().numpy().reshape(-1), sd["bias"].item()


# Feature storage
def feats_dir(out_root, multilayer=False):
    return Path(out_root) / ("features_multilayer" if multilayer else "features")


CACHE_SCHEMA = 2
FEATURE_DIM = 768


def json_digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf8")
    return hashlib.sha256(payload).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=8)
def _backbone_digest(path, size, mtime_ns):
    return file_digest(path)


def backbone_digest():
    path = BACKBONE.resolve()
    stat = path.stat()
    return _backbone_digest(str(path), stat.st_size, stat.st_mtime_ns)


def processing_config():
    return dict(
        implementation_sha256=hashlib.sha256(
            (inspect.getsource(process) + inspect.getsource(build_preprocess)
             + inspect.getsource(_to_rgb)).encode("utf8")).hexdigest(),
        torchvision=str(torchvision.__version__), pillow=PILLOW_VERSION,
        compute_dtype="float32", storage_dtype="float16", n_px=224,
        feature_dim=FEATURE_DIM)


def cache_contract(rows, split, condition, device, multilayer=False):
    contract = dict(schema=CACHE_SCHEMA, split=split, condition=condition,
                n_rows=len(rows), shard_size=SHARD_SIZE,
                manifest_sha256=json_digest(rows),
                sha256=[r["sha256"] for r in rows],
                backbone_sha256=backbone_digest(),
                processing=processing_config(), device=str(device),
                torch=str(torch.__version__))
    if multilayer:
        contract["representation"] = multilayer_representation()
    return contract


def multilayer_representation():
    return dict(site="visual.transformer.resblocks.*.ln_2", token="CLS",
                blocks=list(range(1, MULTILAYER_SHAPE[0] + 1)),
                shape=list(MULTILAYER_SHAPE), extra_l2_normalization=False,
                extractor_sha256=file_digest(Path(__file__).with_name("clip_layers.py")))


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def shard_path(directory, split, condition, index):
    return Path(directory) / f"{split}__{condition}__{index:04d}.npy"


def validate_shard(path, expected_rows, contract_sha256, multilayer=False):
    """Validate the feature shard and its checksum before reuse."""
    path = Path(path)
    done = path.with_suffix(".done.json")
    if not path.exists() or not done.exists():
        raise RuntimeError(f"Incomplete feature shard: {path}")
    record = json.loads(done.read_text(encoding="utf8"))
    if (record.get("contract_sha256") != contract_sha256
            or record.get("sha256") != file_digest(path)):
        raise RuntimeError(f"Feature shard checksum/contract mismatch: {path}")
    arr = np.load(path, allow_pickle=False)
    if (arr.shape != (expected_rows, *(MULTILAYER_SHAPE if multilayer else (FEATURE_DIM,))) or arr.dtype != np.float16
            or not np.isfinite(arr).all()):
        raise RuntimeError(f"Invalid feature shape, dtype or values: {path}")
    return arr


def feature_metadata(out_root, data_root, split, condition, multilayer=False):
    directory = feats_dir(out_root, multilayer)
    path = directory / f"{split}__{condition}.ids.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: feature extraction incomplete; run python -m face_detection.extract_features")
    meta = json.loads(path.read_text(encoding="utf8"))
    if meta.get("schema") != CACHE_SCHEMA:
        raise RuntimeError("Legacy cache has no trusted provenance; use a new output directory.")
    rows = read_rows(data_root, split)
    expected = cache_contract(rows, split, condition, meta["device"], multilayer)
    # Cache validation uses the original extraction device.
    if meta != expected:
        raise RuntimeError(f"{split}/{condition}: data, backbone or preprocessing changed; "
                           "use a new output directory, do not reuse these features.")
    started = directory / f"{split}__{condition}.meta.json"
    if not started.exists() or json.loads(started.read_text(encoding="utf8")) != meta:
        raise RuntimeError(f"Missing or conflicting extraction metadata: {path}")
    return meta


def load_features(out_root, data_root, split, condition, multilayer=False):
    """Load validated feature shards in manifest order."""
    meta = feature_metadata(out_root, data_root, split, condition, multilayer)
    n = meta["n_rows"]
    digest = json_digest(meta)
    parts = []
    for index, start in enumerate(range(0, n, meta["shard_size"])):
        path = shard_path(feats_dir(out_root, multilayer), split, condition, index)
        parts.append(validate_shard(path, min(meta["shard_size"], n - start), digest, multilayer))
    return np.concatenate(parts, axis=0).astype(np.float16 if multilayer else np.float32, copy=False)


def training_provenance(out_root, data_root, multilayer=False):
    pairs = [("train", c) for c in TRAIN_CONDITIONS] + [
        ("val", c) for c in MODEL_SELECT_CONDITIONS]
    return {f"{s}/{c}": json_digest(feature_metadata(out_root, data_root, s, c, multilayer))
            for s, c in pairs}


# Metrics
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -709, 709)))


def auc_score(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def rates_at(y, s, thr):
    """Return (acc, tpr, fpr) using score >= thr for the positive class."""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(s) >= thr
    pos, neg = y == 1, y == 0
    tp = int((pred & pos).sum()); fn = int((~pred & pos).sum())
    fp = int((pred & neg).sum()); tn = int((~pred & neg).sum())
    acc = (tp + tn) / max(1, len(y))
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return acc, tpr, fpr


def best_threshold(y, s):
    """Maximize validation accuracy, breaking ties by lower FPR and then higher threshold."""
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or not len(y):
        raise ValueError("Expected nonempty one-dimensional labels and scores")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Binary labels and finite scores required")
    if len(np.unique(y)) != 2:
        raise ValueError("Validation needs both real and fake images")
    values, inverse = np.unique(s, return_inverse=True)
    positives = np.bincount(inverse, weights=y, minlength=len(values))
    negatives = np.bincount(inverse, weights=1-y, minlength=len(values))
    fn = np.r_[0, np.cumsum(positives)]
    tn = np.r_[0, np.cumsum(negatives)]
    tp = y.sum() - fn
    fp = (1-y).sum() - tn
    thresholds = np.r_[np.nextafter(values[0], -np.inf),
                       values[:-1]/2 + values[1:]/2,
                       np.nextafter(values[-1], np.inf)]
    # For adjacent floats with no representable midpoint, use the upper value.
    thresholds[1:-1] = np.where(thresholds[1:-1] <= values[:-1],
                                values[1:], thresholds[1:-1])
    accuracy = (tp + tn) / len(y)
    fpr = fp / (1-y).sum()
    i = max(range(len(thresholds)), key=lambda j: (accuracy[j], -fpr[j], thresholds[j]))
    return float(thresholds[i]), float(accuracy[i]), float(tp[i]/y.sum()), float(fpr[i])
