"""公共配置与工具：路径、冻结协议常量、条件处理、骨干加载、特征读写、指标。

路径默认相对于本仓库；可使用环境变量或命令行参数覆盖。
本模块复用期中已验证的八条件处理、CLIP加载和特征缓存校验。
"""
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

# ============================== 路径配置 ==============================
WORKSPACE = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DDA4220_DATA_ROOT", WORKSPACE / "data/main"))
WEIGHTS_DIR = Path(os.environ.get(
    "DDA4220_WEIGHTS_DIR", WORKSPACE / "weights"))
OUT_ROOT = Path(os.environ.get("DDA4220_OUT_ROOT", WORKSPACE / "outputs/cache"))

BACKBONE = WEIGHTS_DIR / "ViT-L-14.pt"
FC_ORIG = WEIGHTS_DIR / "fc_weights.pth"


def configure_weights(directory):
    """CLI 覆盖权重目录；不修改其他实验配置。"""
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
        raise RuntimeError("MPS 不可用。请在 Mac 正常终端运行；受限环境可能无法访问 GPU。"
                           "如确需 CPU，请显式使用 --device cpu。")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；Apple GPU 请使用 --device mps 或 auto。")
    return requested

# ============================== 冻结协议常量（勿改） ==============================
TEST_CONDITIONS = ("original", "jpeg90", "jpeg80", "jpeg70", "jpeg60",
                   "resize50", "webp80", "resize50_jpeg70")
TRAIN_CONDITIONS = ("original", "jpeg80", "resize50")
# 模型选择只允许用这 3 个 val 条件（其余 5 个 val 条件仅供诊断阈值使用，防止污染模型选择）
MODEL_SELECT_CONDITIONS = ("original", "jpeg80", "resize50")
# 全部训练配置均未训练过的"共同 unseen"五条件，主成功标准统一用它计算
UNSEEN_COMMON = ("jpeg90", "jpeg70", "jpeg60", "webp80", "resize50_jpeg70")

ALL_PAIRS = ([("train", c) for c in TRAIN_CONDITIONS]
             + [(s, c) for s in ("val", "test") for c in TEST_CONDITIONS])

SHARD_SIZE = 512          # 特征分片大小（断点续跑粒度）
SEEDS = (0, 1, 2)         # L1 每配置的随机种子
HP = dict(lr=1e-3, weight_decay=1e-4, batch_size=256, epochs=100)  # L1 统一训练超参


# ============================== 条件处理 ==============================
# process() 逐行复制自数据包 face_dataset.py（保证条件语义与数据包完全一致），勿改。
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


# ============================== 骨干加载 ==============================
def _to_rgb(image):
    return image.convert("RGB")


def build_preprocess(n_px=224):
    """与仓库 clip.load 返回的 preprocess 完全一致（CLIP 官方 ViT-L/14 归一化参数）。"""
    return Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        _to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])


def _const_value(node):
    """读取图节点的常量值；非常量或不可读时返回 None。

    注：旧版 torch 的 node["value"] 下标语法在 torch 2.x 已移除，这里用 toIValue。
    """
    try:
        return node.output().toIValue()
    except Exception:
        return None


def load_backbone(device="cpu"):
    """torch.jit.load 直载 ViT-L-14.pt + OpenAI CLIP 的 device/dtype 补丁。

    与 benchmark 仓库 clip.load 的 jit 路径等价（本包不依赖仓库代码与 ftfy/regex）。
    档案内部硬编码了 cuda:0 + fp16 的输入转换，这里统一补丁为目标设备 + fp32，
    使用 FP32 计算；不同设备仍可能存在浮点差异。
    """
    device = str(device)
    model = torch.jit.load(str(BACKBONE), map_location="cpu").eval()

    # ---- patch device（把图里硬编码的 cuda 设备常量改写为目标设备） ----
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

    # ---- patch dtype（把图里硬编码的 fp16(=5) 转换改写为 fp32(=6)） ----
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
                    if v == 5:  # 5 = Half
                        inputs[i].node().copyAttributes(float_node)

    model.apply(patch_float)
    patch_float(model.encode_image)
    model.float()

    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, int(model.input_resolution.item())


def load_original_head():
    """L0：原版 UnivFD 线性头（768->1），返回 (weight, bias) 的 numpy 数组。"""
    sd = torch.load(FC_ORIG, map_location="cpu", weights_only=True)
    return sd["weight"].float().numpy().reshape(-1), sd["bias"].item()


# ============================== 特征读写 ==============================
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
    """分片数据与提交记录都有效才允许跳过或读取。"""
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
        raise FileNotFoundError(f"{path}: feature extraction incomplete; run extract_features.py")
    meta = json.loads(path.read_text(encoding="utf8"))
    if meta.get("schema") != CACHE_SCHEMA:
        raise RuntimeError("Legacy cache has no trusted provenance; use a new output directory.")
    rows = read_rows(data_root, split)
    expected = cache_contract(rows, split, condition, meta["device"], multilayer)
    # Extraction on one device can be read on another; the extraction device remains recorded.
    if meta != expected:
        raise RuntimeError(f"{split}/{condition}: data, backbone or preprocessing changed; "
                           "use a new output directory, do not reuse these features.")
    started = directory / f"{split}__{condition}.meta.json"
    if not started.exists() or json.loads(started.read_text(encoding="utf8")) != meta:
        raise RuntimeError(f"Missing or conflicting extraction metadata: {path}")
    return meta


def load_features(out_root, data_root, split, condition, multilayer=False):
    """校验数据、骨干、预处理及各分片内容，再按 CSV 行序读取。"""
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


# ============================== 指标 ==============================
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
    """给定阈值 thr（预测正类 = score >= thr），返回 (acc, tpr, fpr)。"""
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
    """Validation ACC maximum; ties: lower FPR, then higher threshold.

    O(n log n) grouped sorting preserves tied scores and permits predicting
    all-real/all-fake. Thresholds are in the same scale as the supplied scores.
    """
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
