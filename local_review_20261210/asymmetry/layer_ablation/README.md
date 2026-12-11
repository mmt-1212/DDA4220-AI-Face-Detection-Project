# 完整数据选层消融

先看[完整实验报告](../../reports/06_选层归一化与轮次消融.md)。48次训练和八条件测试已完成，逐图指标核验通过。

固定MLP和训练规则，只改变特征来源及是否归一化：

| 特征 | 维度 | 分类头 |
|---|---:|---|
| CLIP最终输出 | 768 | 768→256→ReLU→1 |
| 全部24层均值 | 1024 | 1024→256→ReLU→1 |
| 第12–22层均值 | 1024 | 1024→256→ReLU→1 |
| 单第19层（补充） | 1024 | 1024→256→ReLU→1 |

每种特征分别使用原始尺度、L2归一化后乘18；两个单来源训练方向、各3种子，原定36次训练＋单第19层补充12次，合计48次100轮训练、96个快照。采用原有mixed3增强、BCE损失、AdamW及验证选择规则，并保留第100轮快照。完整设置见[protocol.json](protocol.json)与[单19层协议](single19/protocol.json)。

在审查仓库根目录运行：

```sh
python3 local_review_20261210/asymmetry/layer_ablation/extract_full.py
python3 local_review_20261210/asymmetry/layer_ablation/run_ablation.py
python3 local_review_20261210/asymmetry/layer_ablation/run_single19.py
python3 local_review_20261210/asymmetry/layer_ablation/check_controls.py
python3 local_review_20261210/asymmetry/layer_ablation/verify_complete.py
python3 local_review_20261210/asymmetry/layer_ablation/plot_results.py
```

Apple GPU需在正常终端运行。缓存记录提取设备，不应跨设备混用续跑。训练程序会等待所需特征提取完成，可与提取同时运行。

本轮使用完整期中数据划分，测试包括全部八种处理。第12–22层范围来自前面的探索，结果仍属于后续探索实验。代码、指标和必要配图随仓库共享；特征缓存、新训练权重与逐图压缩分数留在本地。

主要文件（`runs/`、缓存和`*.csv.gz`仅在本地保留）：

- `overview.csv`、`single19/overview.csv`：三种子汇总，包含ACC、BA、AUC、AP、F1、TPR和FPR。
- `metrics.csv`、`single19/metrics.csv`：逐种子、处理、选轮与门槛规则的完整指标。
- `runs/`、`single19/runs/`：配置、100轮训练历史、验证选轮和第100轮权重。
- `test_scores.csv.gz`、`single19/test_scores.csv.gz`：307.2万条测试分数；处理版本和模型输出对应同一批测试图，不是307.2万张独立图片。
- `pilot_excluded/`：排除前期扫描图片及给定同组图片后的3,452张测试图结果；沿用相同模型和验证门槛。
- `verification.json`：48次训练、96个快照、全部逐图分数与指标的核验；`controls_verification.json`保存旧基线复现和提取/融合等价检查。
- `figures/`：对照图、绘图源数据和检查记录。
