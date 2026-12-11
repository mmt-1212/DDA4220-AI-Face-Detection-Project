# 方向不对称诊断

后续已完成：[选层与MLP完整数据实验](../reports/06_选层归一化与轮次消融.md)，含48次训练、八条件测试及排除扫描图片的复核。

先看[诊断报告](../reports/05_方向不对称与特征诊断.md)。本目录共享诊断代码与指标；特征缓存、逐图选样记录和新训练权重留在本地。

在审查仓库根目录运行，使用原有数据、CLIP权重和历史最终特征缓存：

```sh
python3 local_review_20261210/asymmetry/extract_layers.py
python3 local_review_20261210/asymmetry/analyze_layers.py
python3 local_review_20261210/asymmetry/analyze_final.py
python3 local_review_20261210/asymmetry/check_feature_norm.py
python3 local_review_20261210/asymmetry/plot_diagnostics.py
python3 local_review_20261210/asymmetry/verify_outputs.py
```

- `extraction_protocol.json`、`sample_manifest.csv`：720张图片的抽样与四种处理；`features/`保存可续跑的特征分块。
- `archived_head_overview.csv`：完整测试集上，已知/未见生成器在同一Linear/MLP下的对照。
- `final_feature_geometry.csv`、`final_center_angles.csv`、`head_direction_alignment.csv`：特征中心、长度及分类头方向。
- `norm_intervention_overview.csv`：6次特征归一化MLP训练；权重在`norm_trials/`。
- `layer_probe_metrics.csv`：24层、均值和最终输出在三种正则强度下的完整结果；`probe_score_quantiles.csv`保存代表性分数分布。
- `sample_peer_metrics.csv`：原有多层MLP/RINE在配对处理上的重算。
- `figures/`：Python图、PDF/SVG及绘图源数据和检查记录。
- `verification.json`：360个特征分块的哈希与图片顺序、配对处理不变量、指标计数和12个归一化训练快照的核验，全部通过。

CSV中的比例为0—1，报告和图中为百分数。第19层为探索性展示，不是测试前确定的最终模型。
