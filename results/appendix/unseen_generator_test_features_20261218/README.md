# 未见生成器外测特征

供三生成器混合训练后的独立外测使用。共 2,224 张假图，标签均为 1。仅提供冻结 CLIP ViT-L/14 的原始特征，不含分类头、分数或原图。请沿用原验证集确定的阈值。单独使用本包可计算各来源召回率，计算 FPR 或 AUC 需另配对应视图的真人测试集。

| 来源 | 行数 | NPZ 行索引键 |
|---|---:|---|
| StyleGAN3 | 500 | stylegan3 |
| FLUX.1 Dev | 859 | flux1_dev |
| FLUX.1 Pro | 315 | flux1_pro |
| SDXL | 550 | sdxl |

## 读取

`test_O.npz` 使用原图，`test_U.npz` 沿用 [E0–E3 流程](../cross_domain_v2_20261217/replay/README.md)，先用 Bicubic 居中裁切缩放至 192×192，再按 JPEG 质量 90、4:2:0 编码并解码。两种视图均使用原 CLIP 224 像素预处理。16 张基准图在两个视图和两路特征上的最大绝对误差均为 0。

```python
import numpy as np

with np.load("test_U.npz", allow_pickle=False) as z:
    rows = z["flux1_dev"]
    ids = z["image_id"][rows].astype(str)
    final = z["final_raw"][rows].astype(np.float32)
    layer19 = z["layer19_raw"][rows].astype(np.float32)
```

两份 NPZ 行序相同，含 float16 的 final_raw (2224, 768) 和 layer19_raw (2224, 1024)，未归一化。分类前请沿用训练时的特征变换。各生成器键存放 int32 零基行号。image_id、source、filename、sha256 为字节字符串，label 为 uint8。test_index.csv 另含 bank_row 和压缩包内路径 archive_path。

## 来源与校验

- [StyleGAN3](https://zenodo.org/records/18177207) 使用[正式实验](../../external_generalization_20261215/README.md)锁定的 500 张图，逐行核对原图 SHA-256 与旧实验记录。与旧分数表关联时请用本表 sha256 对应旧表 image_id。新 image_id 沿用 replay 的来源前缀加哈希前 20 位。
- [BitMind SyntheticFacesHighQuality-T2I](https://huggingface.co/datasets/bitmind/SyntheticFacesHighQuality-T2I) 使用 small-sample.zip 中全部 1,724 张图片，保留包内顺序。压缩包 SHA-256 为 `b28e450d8a825fed4f17b51ebc2c6c464660144f5f3d0617141eea13757f45be`。
- 原文件 SHA-256 与 replay 的 train、val、test 清单及 [SD1.5 训练补包](../sd15_e3_train_features_20261217/README.md) 逐项比对。此检查仅识别字节完全相同的文件。
- 在本目录运行 `sha256sum -c SHA256SUMS.txt` 校验两个 NPZ 和行序清单。
