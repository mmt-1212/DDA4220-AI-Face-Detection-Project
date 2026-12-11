"""步骤 1/4：冻结 CLIP 特征，支持 CUDA、Apple MPS、CPU 和校验后续跑。"""
import argparse
import json
import os
import platform
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, features as pillow_features
from torch.utils.data import DataLoader, Dataset

from . import common
from .clip_layers import IntermediateCLIP


class _ShardDataset(Dataset):
    def __init__(self, data_root, rows, condition, n_px):
        self.root = str(data_root)
        self.rows = rows
        self.condition = condition
        self.pre = common.build_preprocess(n_px)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = (Path(self.root) / row["path"]).resolve()
        if not path.is_relative_to(Path(self.root).resolve()):
            raise ValueError(f"Image path outside data directory: {path}")
        data = path.read_bytes()
        if common.hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise RuntimeError(f"Image SHA-256 mismatch: {path}")
        with Image.open(BytesIO(data)) as im:
            x = self.pre(common.process(im.convert("RGB"), self.condition))
        return x, i


def ensure_contract(directory, contract):
    """开始计算前持久化身份；已有分片不允许被新 CSV/配置重新标记。"""
    split, cond = contract["split"], contract["condition"]
    path = directory / f"{split}__{cond}.meta.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != contract:
            raise RuntimeError(f"Cache identity changed for {split}/{cond}. "
                               "Use a new --out-root; existing features were not modified.")
    else:
        if any(directory.glob(f"{split}__{cond}__*.npy")) or (
                directory / f"{split}__{cond}.ids.json").exists():
            raise RuntimeError("Old shards have no trusted metadata; use a new --out-root.")
        common.atomic_json(path, contract)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--batch-size", type=int, default=None,
                    help="defaults: cuda=32, mps=8, cpu=4")
    ap.add_argument("--workers", type=int, default=None,
                    help="defaults: CUDA/Linux=8; MPS, macOS and CPU=0")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--multilayer", action="store_true", help="Cache the 24 RINE CLS features")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only N rows/pair, isolated under features_trial/limit_N")
    ap.add_argument("--pairs", nargs="+", default=None, metavar="SPLIT/COND")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if (args.limit is not None and args.limit < 1) or args.threads < 1:
        ap.error("--limit and --threads must be positive")
    common.configure_weights(args.weights_dir)
    data_root = (Path(args.data_root) if args.data_root else common.DATA_ROOT).resolve()
    out_root = (Path(args.out_root) if args.out_root else common.OUT_ROOT).resolve()
    device = common.select_device(args.device)
    if args.device == "auto" and device == "cpu" and platform.system() == "Darwin":
        print("WARNING: Apple GPU unavailable in this process; auto selected CPU. "
              "Use --device mps in a normal Mac terminal to require GPU.", flush=True)
    bs = args.batch_size if args.batch_size is not None else {
        "cuda": 32, "mps": 8, "cpu": 4}[device]
    workers = args.workers if args.workers is not None else (
        8 if device == "cuda" and platform.system() == "Linux" else 0)
    if bs < 1 or workers < 0:
        ap.error("--batch-size must be positive and --workers nonnegative")
    torch.set_num_threads(args.threads)
    if not pillow_features.check("webp"):
        raise RuntimeError("Pillow WebP support is required for the eight-condition protocol")
    pairs = list(common.ALL_PAIRS)
    if args.multilayer:
        pairs = [(split, condition) for split, condition in pairs
                 if split != "val" or condition in common.MODEL_SELECT_CONDITIONS]
    if args.pairs:
        pairs = []
        for value in args.pairs:
            pair = tuple(value.split("/"))
            if pair not in common.ALL_PAIRS:
                ap.error(f"Unknown split/condition: {value}")
            if pair not in pairs:
                pairs.append(pair)
    trial = args.limit is not None
    fdir = common.feats_dir(out_root, args.multilayer)
    if trial:
        fdir = fdir.with_name(fdir.name + "_trial") / f"limit_{args.limit}"
    feature_shape = common.MULTILAYER_SHAPE if args.multilayer else (common.FEATURE_DIM,)
    fdir.mkdir(parents=True, exist_ok=True)
    # Refuse stale caches before loading the model or touching any existing shards.
    prepared = []
    for split, cond in pairs:
        rows = common.read_rows(data_root, split)
        if trial:
            rows = rows[:args.limit]
        contract = common.cache_contract(rows, split, cond, device, args.multilayer)
        ensure_contract(fdir, contract)
        prepared.append((split, cond, rows, contract))

    t0 = time.time()
    model, n_px = common.load_backbone(device)
    if n_px != 224:
        raise RuntimeError("Expected CLIP ViT-L/14 with input resolution 224")
    print(f"model loaded ({time.time()-t0:.1f}s), device={device}, n_px={n_px}, "
          f"batch={bs}, workers={workers}", flush=True)
    print(f"feature output={fdir}", flush=True)
    encoder = IntermediateCLIP(model) if args.multilayer else None
    summary = []
    with torch.inference_mode():
        if encoder is not None:
            probe = torch.linspace(-1, 1, 3 * n_px * n_px, device=device).reshape(1, 3, n_px, n_px)
            _, reconstructed = encoder(probe)
            torch.testing.assert_close(reconstructed, model.encode_image(probe), atol=2e-3, rtol=2e-3)
            print("Intermediate extractor agrees with original CLIP on the parity probe", flush=True)
        for split, cond, rows, contract in prepared:
            n = len(rows)
            digest = common.json_digest(contract)
            tp = time.time()
            done = skipped = 0
            for si, start in enumerate(range(0, n, common.SHARD_SIZE)):
                shard_rows = rows[start:min(start + common.SHARD_SIZE, n)]
                out = common.shard_path(fdir, split, cond, si)
                sidecar = out.with_suffix(".done.json")
                if out.exists() and sidecar.exists():
                    common.validate_shard(out, len(shard_rows), digest, args.multilayer)
                    # Verify source bytes as well; a modified image must not reuse cached features.
                    for row in shard_rows:
                        path = (data_root / row["path"]).resolve()
                        if not path.is_relative_to(data_root):
                            raise ValueError(f"Image outside data root: {path}")
                        if common.file_digest(path) != row["sha256"]:
                            raise RuntimeError(f"Image SHA-256 mismatch: {path}")
                    skipped += len(shard_rows)
                    continue
                dl = DataLoader(_ShardDataset(data_root, shard_rows, cond, n_px),
                                batch_size=bs, shuffle=False, num_workers=workers,
                                pin_memory=(device == "cuda"))
                arr = np.empty((len(shard_rows), *feature_shape), dtype=np.float16)
                for x, idx in dl:
                    x = x.to(device, non_blocking=(device == "cuda"))
                    features = encoder(x)[0] if encoder is not None else model.encode_image(x)
                    f = features.float().cpu().numpy()
                    if f.shape != (len(idx), *feature_shape) or not np.isfinite(f).all():
                        raise RuntimeError("Invalid CLIP output")
                    arr[np.asarray(idx)] = f.astype(np.float16)
                if not np.isfinite(arr).all():
                    raise RuntimeError("Feature overflow while converting to float16")
                tmp = out.with_suffix(".tmp.npy")
                np.save(tmp, arr, allow_pickle=False)
                os.replace(tmp, out)
                common.atomic_json(sidecar, dict(contract_sha256=digest,
                                                sha256=common.file_digest(out)))
                done += len(shard_rows)
                rate = (time.time() - tp) / max(1, done)
                print(f"[{split}/{cond}] {done+skipped}/{n} "
                      f"{rate:.3f}s/image elapsed={time.time()-tp:.0f}s", flush=True)
            # Completion is committed only after all shards have valid checksums.
            for si, start in enumerate(range(0, n, common.SHARD_SIZE)):
                common.validate_shard(common.shard_path(fdir, split, cond, si),
                                      min(common.SHARD_SIZE, n-start), digest, args.multilayer)
            common.atomic_json(fdir / f"{split}__{cond}.ids.json", contract)
            elapsed = time.time()-tp
            summary.append(dict(split=split, condition=cond, computed=done,
                                skipped=skipped, seconds=elapsed))
            print(f"completed {split}/{cond}: computed={done}, skipped={skipped}", flush=True)
    common.atomic_json(fdir / "last_run.json", dict(device=device, trial=trial, pairs=summary))
    print(f"done: {sum(r['computed'] for r in summary)} new image versions; "
          f"{time.time()-t0:.1f}s including model load", flush=True)


if __name__ == "__main__":
    main()
