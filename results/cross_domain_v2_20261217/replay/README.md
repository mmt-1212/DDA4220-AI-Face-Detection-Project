# E0–E3 双向实验数据与 E3 复现

本目录对应 [12 月 17 日 v2 结果](../README.md)。A 组的方向名为 `stargan`，用 StarGAN 训练，测试 VQGAN。B 组为 `vqgan`，用 VQGAN 训练，测试 StarGAN。两个方向都测 SD1.5 和选做的 Palette。下载整个 `cross_domain_v2_20261217` 目录即可核对实验表。读取缓存、运行 E3 和重训分类头都不需要人脸原图、CLIP 骨干权重或 GPU。

## 文件入口

| 数据 | 文件 | 内容 |
|---|---|---|
| E3 训练缓存 | [基础图](features/train_original.npz) · [JPEG 80](features/train_jpeg80.npz) · [缩半](features/train_resize50.npz) | 每个方向 750 IMDB、750 FFHQ、1,500 张本方向假图，共 3,000 张。两方向合并去重后每视图 4,500 张 |
| 验证缓存 | [原图](features/val_original.npz) · [JPEG 80](features/val_jpeg80.npz) · [缩半](features/val_resize50.npz) | 每方向 1,000 张 IMDB 和 500 张本方向假图。两方向共 2,000 张 |
| 测试缓存 | [O](features/test_O.npz) · [U](features/test_U.npz) | 每方向 5,000 张主测试图和 500 张 Palette。两方向合并去重后每种处理 6,500 张 |
| 逐图分数 | A 组 [验证](scores/stargan_val.npz) 和 [测试](scores/stargan_test.npz) · B 组 [验证](scores/vqgan_val.npz) 和 [测试](scores/vqgan_test.npz) | E0–E3、种子 0/1/2、Final logit、Layer19 logit 和 Fusion 分数 |
| 划分和行序 | [FFHQ 和 CelebA](indices/ffhq_celeba.csv) · [E3 训练](indices/train.csv) · [验证](indices/val.csv) · [测试](indices/test.csv) | 以 image_id 和源文件 SHA-256 关联。划分清单包含分片名和从 0 开始的行号 |
| E3 模型 | [12 份分类头权重](weights/) · [配置](config.json) · [验证门槛](../calibration.csv) | 两方向、三种子、两路 MLP，固定第 100 轮。Fusion 由两路分数计算 |
| 源码 | [A 组拟合](source/handoff/stargan/fit.py) · [B 组拟合](source/handoff/vqgan/fit.py) · [训练循环](source/tmp/ablation_rerun/run_controls.py) · [三视图采样](source/tmp/ablation_rerun/face_detection/train.py) | 原运行源码保存在 source 下。用 [replay.py](replay.py) 从本次导出的缓存调用同一训练循环 |

FFHQ 在 E2 和 E3 有 750 张训练图，500 张留出图用于全部组测试。此前看过的 100 张均已排除。CelebA 的 1,000 张只用于测试。按 [配置](config.json) 中的上游数据版本和分片取出图像原始字节，再校验 SHA-256。仓库不提供原图、人名和身份分组。图片 ID 和哈希用于匹配样本。没有验证跨库身份完全互斥。

## 直接使用

在本目录运行以下命令。前两条只需 Python 和 NumPy。逐图复核要用上级目录的指标和校准表。CSV 导出包含所有实验和种子，写入新指定的目录，便于用 pandas 读取。

```shell
python verify_scores.py
python replay.py --csv exported
```

复放或重训还需 PyTorch、torchvision、Pillow 和 scikit-learn，原环境版本见 [配置](config.json)。在相同的 CPU 线程设置下运行。不同平台的浮点计算可能引入微小差异。重训仅在内存中比较，不覆盖交付权重。

```shell
python replay.py
python replay.py --direction stargan --seed 0 --refit
python replay.py --refit
```

第一条检查两方向缓存哈希并用已交付的 E3 权重计算验证和测试分数。第二条重训 A 组种子 0 的两个头。第三条重训完整 12 个头并比较参数。检查点以 `torch.load(path, map_location="cpu", weights_only=True)` 读取，参数保存在 `state`，训练记录在 `meta`。

## 特征的排列和处理

每个特征 NPZ 的 `final_raw` 是 768 维，`layer19_raw` 是第 19 块 ln_2 的 1,024 维 CLS，均保留缓存中的 float16。另有 `label`（假为 1）、`image_id`（ASCII）和 `stargan`、`vqgan` 两个整数行索引。先应用对应方向的行索引，再使用特征和标签。CSV 中 bank_row 为共享数组行号，stargan_row 和 vqgan_row 是还原方向顺序后的行号，空白表示该方向没有用到这张图。

```python
import numpy as np
from replay import load_features

final, layer, y, ids = load_features("train", "original", "stargan")
final = final.astype(np.float32)
layer = layer.astype(np.float32)
layer = 18 * layer / np.maximum(np.linalg.norm(layer, axis=1, keepdims=True), 1e-12)
print(final.shape, layer.shape, y.shape)
```

E3 的训练基础图已统一为居中裁切、双三次缩至 192 × 192、JPEG 质量 90 和 4:2:0 后解码的 U。训练文件名中的 original 表示 U 基础图。其余两路在 U 上继续 JPEG 80 或缩半。验证三视图从 O 出发。测试 O 为解码原图，U 为统一处理，真假两侧相同。原始脚本依赖实验工作区、图像和旧缓存，source 仅保留原实现供查阅和调用。若只复现 E3，可直接按上面的命令运行。

## 分数和校准

分数文件中 `logits` 的轴依次为实验、种子、视图、图片、输出。对应字段为 `experiments`、`seeds`、`views`、`image_id` 和 `channels`。验证形状为 (4, 3, 3, 1500, 3)，测试为 (4, 3, 2, 5500, 3)。最后一轴按 Final logit、Layer19 logit、Fusion 分数排序。Fusion 是两路 logit 分别减去验证真人中位数、除以四分位距后的均值。使用各自的 [门槛](../calibration.csv)，分数达到门槛判假。

```python
import numpy as np
from replay import load_features

_, _, _, ids = load_features("test", "O", "vqgan")
with np.load("scores/vqgan_test.npz", allow_pickle=False) as z:
    assert np.array_equal(z["image_id"].astype(str), ids)
    main = z["origin"] == "archived_main"
    two_logits = z["logits"][3, 0, 0, main, :2]
    print(two_logits.shape)  # (5000, 2)
```

**验证假图是交接时补算的。** 原实验只使用 1,000 张 IMDB 验证真人的三视图分数校准。验证文件中这部分标为 `archived_real`，两路分数直接取自归档，Fusion 按原参数计算。每方向 500 张验证假图使用已锁定的 E0–E3 头额外前向计算，标为 `supplemental_fake`，没有参与模型选择、训练或校准。测试文件中 `archived_main` 和 `archived_palette` 均来自原归档。主表需排除 Palette。

[导出检查](export_checks.json) 记录与本机归档分数的偏差。[校验清单](SHA256SUMS.txt) 可用 `python replay.py --hash-only` 复查。数值核验脚本 [verify_scores.py](verify_scores.py) 从缓存顺序和分数复核 72 个阈值、主表及 Palette 的 1,296 行指标。配对区间的原始身份分组未公开。
