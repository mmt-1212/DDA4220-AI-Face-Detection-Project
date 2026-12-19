# SD1.5 训练特征补包

这批特征供后续混合生成器训练使用。原始样本来自旧实验包中 `train_manifest.csv` 的全部 1,500 张 SD1.5 假图，按该清单顺序导出。训练图按文件 SHA‑256 去重，与队友 `sd.csv` 对应的 500 张测试假图零重合。训练和测试在解码 RGB 像素上也没有完全相同的图片。测试包的 500 个 SHA‑256 全部匹配已发布的 [A/B 测试清单](../cross_domain_v2_20261217/replay/indices/test.csv)。

| E3 训练视图 | 缓存 | 含义 |
| --- | --- | --- |
| `original` | [train_original.npz](train_original.npz) | 直接使用 E3 统一处理后的基图 |
| `jpeg80` | [train_jpeg80.npz](train_jpeg80.npz) | 对同一基图继续做 JPEG80 压缩 |
| `resize50` | [train_resize50.npz](train_resize50.npz) | 对同一基图继续做缩半处理 |

三个视图共用同一批样本及行序，与已有 [E3 缓存](../cross_domain_v2_20261217/replay/README.md) 采用相同的数据列和精度。每个文件中 `final_raw` 为 (1500, 768)，`layer19_raw` 为 (1500, 1024)，均为原始 float16 特征。另存 `image_id`、`label` 和整数索引 `sd15`。标签均为 1。`sd15` 给出对应训练行序，此补包的共用数组已按这个行序保存。

基图先居中裁切、双三次插值到 192 × 192、以质量 90 和 4:2:0 重新编码为 JPEG 并解码。再使用原 E3 的视图处理及 CLIP 224 像素预处理。[核验记录](verification.json) 包含冻结 ViT-L/14 的 SHA-256、软件版本和原 E3 共同样本检测。本次仅提取特征。用于分类头训练时，保持既有配置，将 Final 转 float32，Layer19 转 float32 后做逐图 L2 归一化乘 18。

```python
import numpy as np

with np.load("train_original.npz", allow_pickle=False) as bank:
    order = bank["sd15"]
    final = bank["final_raw"][order].astype(np.float32)
    layer19 = bank["layer19_raw"][order].astype(np.float32)
    layer19 = 18 * layer19 / np.maximum(
        np.linalg.norm(layer19, axis=1, keepdims=True), 1e-12
    )
    labels = bank["label"][order]
    image_ids = bank["image_id"][order].astype(str)
```

[训练索引](train_index.csv) 给出图像 ID、SHA‑256 与行号。`bank_row` 为特征数组行，`sd15_row` 为还原 SD1.5 顺序后的行，`old_manifest_row` 为旧训练清单中从零开始的行号，不计表头。

在本目录运行 `python verify_features.py` 即可复核文件哈希、维数、精度、ID 顺序、训练标签和已发布测试清单的交集。运行需 NumPy，读取的测试索引位于同一仓库的 E3 复现目录。[提取脚本](extract_sd15.py) 保留本地实际运行的代码和旧实验目录依赖。
