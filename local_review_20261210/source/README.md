# DDA4220 多层分类头训练

在解压后的目录运行。需要 Python 3.10+。

```bash
python3 -m pip install -r requirements.txt
```

## 多层 MLP 和 RINE（第 3／4／7／8／11／12 组）

沿用组内期中包的原图和三份清单，以及 OpenAI CLIP ViT-L/14 的 `weights/ViT-L-14.pt`。运行：

```bash
python3 -m face_detection.extract_features --multilayer --data-root data/main --weights-dir weights --out-root cache --device auto
python3 scripts/run_six_groups.py --multilayer --data-root data/main --feature-root cache --weights-dir weights --out-root results/multilayer_six
```

如需在 GPU 上训练头，可给第二条命令加 `--head-device auto`。提取使用独立的 `cache/features_multilayer`，正式实验的 14 个必需 split/condition 约占 2.6 GiB。可用 `--pairs` 额外提取其他验证条件。提取启动时比较重建的最终 CLIP 输出与原始 `encode_image`，随后核验每个分片。

- 两个头共用 24 层 `ln_2` 的 CLS token，每层 1024 维，缓存使用 FP16，训练按批转为 FP32。
- 多层 MLP 对各层做共享投影、等权平均，再用 ReLU 和线性层分类。RINE 使用两段各两层的投影和逐特征 softmax 层权重。两个头的隐藏维都是 256。
- RINE 参照 [ECCV 2024 论文](https://arxiv.org/abs/2402.19091)与[作者代码](https://github.com/mever-team/rine)。对比损失采用温度 0.07、权重 0.2，保留作者代码中 BCE 求和与 SupCon 求均值的相对权重，并以批大小归一化总损失。训练预算、增强和验证规则沿用 DDA4220。
- 六组分别用双来源、StarGAN 单来源、VQGAN 单来源训练，每组种子 0／1／2，共 18 次。单来源模型测试另一生成器和真人，每次测试八个处理条件。
- 输出含训练配置、日志、权重、逐图预测、逐种子指标与 `metrics_summary.csv`。基线专用报告及核验脚本仍以原六组结果为输入。
