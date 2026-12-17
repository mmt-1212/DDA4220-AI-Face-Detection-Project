"""Extract the old package's 1500 SD1.5 training fakes using the E3 feature contract."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import PIL
from PIL import Image
import torch

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
OLD = ROOT / "DDA4220_experiment_package" / "data"
RUNTIME = ROOT / "tmp" / "ablation_rerun"
PROBES = ROOT / "data" / "real_faces_v2_20261217"
GIT = ROOT / "tmp" / "github_sync_20261215"
REPLAY = GIT / "results" / "cross_domain_v2_20261217" / "replay"
BASELINE = ROOT / "handoff" / "stargan" / "run.json"
VIEWS = ("original", "jpeg80", "resize50")
BATCH = 24
CHUNK = 480
sys.path[:0] = [str(RUNTIME), str(PROBES)]
from face_detection import common
from face_detection.clip_layers import IntermediateCLIP
from probe16 import unified


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export_npz(path, compressed=False, **payload):
    temporary = path.with_suffix(".part.npz")
    save = np.savez_compressed if compressed else np.savez
    save(temporary, **payload)
    temporary.replace(path)


def read_sd_rows(path):
    return [(i, row) for i, row in enumerate(read(path))
            if row["Target"] == "1" and row["pkg_path"].startswith("images/sd15/")
            and "/StableDiffusion1.5/" in row["Image Path"]]


def source():
    original_manifest = OLD / "train_manifest.csv"
    assert digest(original_manifest) == "38859e9b726521e0718c7fd74bee3dc0b4f1b53bf65cd3eed8ba2b881d3b6c83"
    train = read_sd_rows(original_manifest)
    assert len(train) == 1500 and len({r["pkg_path"] for _, r in train}) == 1500
    result = []
    for bank_row, (row, record) in enumerate(train):
        d = digest(OLD / record["pkg_path"])
        result.append(dict(bank_row=bank_row, sd15_row=bank_row, image_id="sd15_"+d[:20],
                           source="sd15", label=1, sha256=d, old_manifest_row=row,
                           local=record["pkg_path"]))
    train_hash = {r["sha256"] for r in result}
    assert len(train_hash) == 1500
    test_pack = {digest(OLD/r["pkg_path"]) for _,r in read_sd_rows(OLD/"test_sd_manifest.csv")}
    assert len(test_pack) == 500
    wx = Path.home()/"xwechat_files"
    test_zip = next(wx.glob("*/msg/file/2026-12/DDA4220_SD15_500(1).zip"))
    with ZipFile(test_zip) as z:
        names = [f for f in z.namelist() if Path(f).suffix.lower() in (".jpeg", ".jpg", ".png")]
        actual_test = {sha(z.read(f)) for f in names}
        with z.open("sd.csv") as f:
            listed_test = {r["sha256"] for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))}
    published_test = {r["sha256"] for r in read(REPLAY/"indices/test.csv") if r["source"] == "sd15"}
    assert len(actual_test) == len(names) == 500 and actual_test == listed_test == published_test == test_pack
    assert train_hash.isdisjoint(actual_test)
    return result, train_hash, actual_test


def decode(path, checksum):
    data = path.read_bytes()
    assert sha(data) == checksum
    with Image.open(io.BytesIO(data)) as p:
        return p.convert("RGB")


@torch.inference_mode()
def probe(encode, prep):
    manifest = read(PROBES/"probe16_ids.csv")
    expected_pixels = {(r["view"], r["image_id"]):r["rgb_sha256"] for r in read(PROBES/"probe16_pixels.csv")}
    result = {}
    with np.load(PROBES/"probe16_features.npz", allow_pickle=False) as refs:
        assert refs["ids"].tolist() == [r["image_id"] for r in manifest]
        for view in ("O","U"):
            images = [decode(ROOT/r["relative_path"], r["sha256"]) for r in manifest]
            if view == "U":
                images = [unified(image) for image in images]
            assert all(sha(image.tobytes()) == expected_pixels[view,r["image_id"]]
                       for image,r in zip(images,manifest,strict=True))
            raw, final = encode(torch.stack([prep(image) for image in images]).cuda())
            columns = {"final":final.cpu().numpy(), "layer19_raw":raw[:,18,:].cpu().numpy()}
            result[view] = {k:float(np.max(np.abs(v - refs[f"{view}_{k}"]))) for k,v in columns.items()}
            assert max(result[view].values()) < .001, result
    print("E3 probe matched both views:", result, flush=True)
    return result


@torch.inference_mode()
def main():
    started = time.monotonic()
    torch.set_num_threads(4)
    common.configure_weights(RUNTIME/"weights")
    metadata = json.loads(BASELINE.read_text(encoding="utf-8-sig"))
    provenance = {p.relative_to(ROOT).as_posix():digest(p) for p in
                  [RUNTIME/"face_detection/common.py",RUNTIME/"face_detection/clip_layers.py",PROBES/"probe16.py"]}
    for name, value in provenance.items():
        assert metadata["code_sha256"][name] == value, name
    backbone = common.backbone_digest()
    versions = {"torch":str(torch.__version__), "torchvision":common.torchvision.__version__,
                "Pillow":PIL.__version__, "numpy":np.__version__, "device":torch.cuda.get_device_name()}
    assert backbone == metadata["clip_sha256"]
    assert versions == {k:metadata["versions"][k] for k in versions}, versions
    rows, train_sha, test_sha = source()
    assert tuple(common.TRAIN_CONDITIONS) == VIEWS
    print("1500 legacy train images and 500 test images verified; no overlap", flush=True)
    export = HOME/"publish"
    export.mkdir(exist_ok=True)
    manifest = export/"train_index.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        cols = [k for k in rows[0] if k != "local"]
        out = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    ids = np.array([r["image_id"] for r in rows], dtype="S32")
    index = np.arange(len(rows), dtype=np.int32)
    labels = np.ones(len(rows), dtype=np.uint8)
    signature = sha(json.dumps({"backbone":backbone,"runtime":versions,"source":provenance,
                                "extractor":digest(Path(__file__)),"order":digest(manifest),"batch":BATCH},
                               sort_keys=True).encode())
    device = common.select_device("cuda")
    network, size = common.load_backbone(device)
    assert size == 224
    encode = IntermediateCLIP(network)
    prep = common.build_preprocess(size)
    recheck = probe(encode, prep)

    def transform(row, view):
        image = decode(OLD/row["local"],row["sha256"])
        return prep(common.process(unified(image), view))

    array_hashes = {}
    with ThreadPoolExecutor(5) as pool:
        for view in VIEWS:
            pieces = []
            for start in range(0,len(rows),CHUNK):
                end = min(start+CHUNK,len(rows))
                part = HOME/f"cache_{view}_{start:04d}.npz"
                if not part.exists():
                    blocks = []
                    for offset in range(start,end,BATCH):
                        records = rows[offset:min(end,offset+BATCH)]
                        batch = list(pool.map(lambda r:transform(r,view), records))
                        raw, final = encode(torch.stack(batch).cuda())
                        values = torch.cat((final,raw[:,18,:]),dim=1).half().cpu().numpy()
                        assert np.all(np.isfinite(values))
                        blocks.append(values)
                    features = np.vstack(blocks)
                    export_npz(part, features=features, image_id=ids[start:end], signature=signature)
                with np.load(part,allow_pickle=False) as z:
                    assert z["signature"].item() == signature
                    np.testing.assert_array_equal(z["image_id"], ids[start:end])
                    values = z["features"]
                    assert values.shape == (end-start,1792) and values.dtype == np.float16
                    assert np.all(np.isfinite(values))
                    pieces.append(values)
                print(f"{view} {end}/{len(rows)} ({time.monotonic()-started:.0f}s)",flush=True)
            features = np.vstack(pieces)
            final, layer19 = features[:,:768], features[:,768:]
            output = export/f"train_{view}.npz"
            export_npz(output,compressed=True,final_raw=final,layer19_raw=layer19,image_id=ids,
                       label=labels,sd15=index)
            with np.load(output,allow_pickle=False) as loaded:
                for n, expected in (("final_raw",final),("layer19_raw",layer19),("image_id",ids),
                                    ("label",labels),("sd15",index)):
                    np.testing.assert_array_equal(loaded[n],expected)
            array_hashes[view] = {"final_raw":sha(final.tobytes()), "layer19_raw":sha(layer19.tobytes())}
    proof = {
        "protocol":"E3 normalized base, original / jpeg80 / resize50 mixed3 views",
        "base_preprocessing":metadata["processing"]["U"], "views":list(VIEWS), "inference_batch":BATCH,
        "clip_input_size":size, "clip_sha256":backbone, "versions":versions, "source_sha256":provenance,
        "clip_compute":"float32", "storage":"float16", "train_manifest_sha256":digest(OLD/"train_manifest.csv"),
        "number_training_images":len(train_sha), "number_confirmed_test_images":len(test_sha),
        "training_and_test_sha256_overlap":0,
        "sorted_published_test_hashes_sha256":sha("".join(sorted(test_sha)).encode()),
        "probe_count":16, "probe_max_abs_error_by_view_and_branch":recheck, "array_sha256_by_view":array_hashes,
        "extractor_sha256":digest(Path(__file__)),
    }
    (export/"verification.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("Exported three aligned feature banks",flush=True)


if __name__ == "__main__":
    main()

