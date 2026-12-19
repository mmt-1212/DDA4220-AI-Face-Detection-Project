# DiFuse | DDA4220 Deep Learning

DiFuse detects generated faces with two classifiers on frozen CLIP ViT-L/14 features. One uses the final 768-dimensional projection. The other uses the 1,024-dimensional CLS token from block 19, normalized to length 18. We scale each logit using its median and interquartile range on real validation images, then average the scores. The threshold limits false positives to at most 1% in each validation view. Test rates can differ.

## 1. Verify the submitted results on CPU

Open a terminal in this folder. Use Python 3.11 or 3.12 and a virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

On Windows, use `py -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. The verifier only imports NumPy, PyTorch and scikit-learn. After installation it runs offline without images, CLIP weights or the original repository.

Expected first line of results

```text
12 heads checked on 50 example inputs. Matched 180 archived metric rows.
```

The verifier tests both heads for each training source and seed. It recalculates calibration from stored validation logits and computes metrics from saved test logits. For Table 3 it combines internal scores with three external sources from the team's per-seed metrics. It checks the DiFuse rows to two decimal places. It does not run external images through CLIP. See [the experiment index](EXPERIMENTS.md) for the scope of each comparison.

- Expected console output is in `results/verification.txt`.
- Each run writes `outputs/recomputed.csv`. All five metrics in that file are percentages. R1 is the highest recall on the test ROC at FPR up to 1%.
- Setting A trains on StarGAN and tests internally on VQGAN. Setting B reverses the direction. Both use real IMDB-WIKI faces. Fake is the positive class. Historical files call DiFuse "fusion".

## 2. Folder guide

|Path|Contents|
|---|---|
|`data/main/`|Fixed train, validation and test manifests with relative image paths and SHA-256 values|
|`data/external/`|SD1.5 and Palette file lists for reference. Their paths refer to the external data collection.|
|`face_detection/`|Shared preprocessing, CLIP extraction, models, training, evaluation and appendix experiments|
|`weights/`|12 DiFuse heads by training source and seed, plus 12 linear heads under midterm. See [the inventory](WEIGHTS.csv).|
|`results/`|Example features, logits, calibration, numbered experiment folders and report tables|
|`outputs/`|Generated locally when running scripts|
|`licenses/`|Third-party license text. See [notices](THIRD_PARTY_NOTICES.md).|

## 3. Optional training from images

Skip this section for the offline check. Full training needs the original images listed in the three CSV files under `data/main/`, with each path relative to that folder. Place the OpenAI CLIP ViT-L/14 TorchScript checkpoint in `weights/ViT-L-14.pt`. Use a Pillow build with WebP support. Raw images, external pretrained weights and full feature caches are excluded.

To use other locations, set `DDA4220_DATA_ROOT` to the folder containing the three manifests and images, `DDA4220_WEIGHTS_DIR` to the checkpoint directory, and `DDA4220_OUT_ROOT` to the cache directory. Defaults are package-relative. Keep these settings consistent across commands. The tested PyTorch and torchvision pair was 2.8.0 and 0.23.0.

Run these commands from the package root. Both extraction passes are needed for DiFuse. The second stores all 24 blocks for the layer studies.

```sh
python -m face_detection.extract_features --device cpu
python -m face_detection.extract_features --device cpu --multilayer
python -m face_detection.train_difuse --task stargan --seed 0
python -m face_detection.evaluate_difuse --task stargan --seed 0
```

Repeat the last two commands with `vqgan` for setting B. The report uses seeds 0, 1 and 2. Training writes under `outputs/training/runs/`. Evaluation uses the epoch-100 pair, recalibrates on real validation images and saves internal transfer results under `outputs/training/evaluation/`. The submitted weights remain unchanged. Use a fresh output location or back up generated files before repeating a run.

## 4. Baselines and ablations

After extraction, the following example trains and tests a local RINE baseline.

```sh
python -m face_detection.train --task stargan --head rine --seeds 0 --augmentation mixed3
python -m face_detection.evaluate --checkpoint outputs/runs/stargan/rine/mixed3/seed0/head.pt --test-source vqgan --out-root outputs/rine_eval
```

Local training and the released models in Table 3 use different weights. To evaluate the released UnivFD head, supply `weights/fc_weights.pth` and replace the checkpoint argument and its path with `--published-head`. The released RINE checkpoint and its inference environment are outside this package.

|Module under `face_detection`|Purpose|
|---|---|
|`train` and `evaluate`|Linear, MLP, multi-layer MLP and RINE baselines|
|`train_difuse`|Select a representation with `--branch` and scaling with `--normalization`. Standard evaluation expects the two default branches.|
|`layer_probes`|Exploratory ridge probes on original and JPEG80 views|
|`loss_trials`|Full appendix loss comparison across both directions and three seeds|
|`augmentation`|Train the four linear augmentation variants on final features|

Run `python -m face_detection.MODULE --help` with a module name from the table. The appendix commands can train multiple models. They are optional.
