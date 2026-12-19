# 实验性探索归档

本目录集中保存正文主线之外的扩展、缓存、旧复算方案与历史计划。文件仅做归档，未删除权重、分数、特征或原始记录。正式入口为 [DiFuse_Code](../../DiFuse_Code/README.md)，分类依据及移动校验见 [归档说明](归档说明_20261219.md) 和 [文件清单](归档清单_20261219.csv)。

## 未进入正文主线的探索

| 目录 | 内容 |
| --- | --- |
| [cross_domain_v2_20261217](cross_domain_v2_20261217/README.md) | E0–E3、真人来源与统一编码对照、复现缓存 |
| [review_20261218](review_20261218/) | 双模型组合、错误重叠、Bootstrap 区间、其他事后分析 |
| [sd15_e3_train_features_20261217](sd15_e3_train_features_20261217/README.md) | SD1.5 训练补充特征，不属于正文单生成器主模型 |
| [unseen_generator_test_features_20261218](unseen_generator_test_features_20261218/README.md) | FLUX、SDXL 和 StyleGAN3 的 O/U 外测特征，不与正文固定测试协议混用 |
| [legacy_replay_20261213](legacy_replay_20261213/) | 旧交接包的 05_复算，包括几何、格式、crossfit 和多视图扩展 |
| [quality_calibration_20261215](quality_calibration_20261215/) | 未纳入最终报告的逐质量阈值校准对照 |
| [historical_plans](historical_plans/) | 历史计划及未采用路线 |
| [historical_navigation](historical_navigation/) | 整理前的入口快照，保留原文及当时路径 |

## 已被附录 B 引用的补充

[sdxl_M0-M4_20261218](sdxl_M0-M4_20261218/README.md) 保存训练来源多样性实验。最终报告附录 B.1 已采用 M0–M4，交付包也附带对应表格。这些材料仍与正文模型隔离，但不能称为未上报结果。附录 B.2 的等量联合训练证据保留在 [planned_experiments_20261216](../planned_experiments_20261216/README.md)。

M0–M4、cross_domain、SD1.5 训练特征和外测特征保留原来的同级布局，避免破坏已有复现脚本。目录名称中的“可删”表示可从正文交付中排除，不等于建议删除附录原始证据。正式离线核验与历史大规模复跑的覆盖范围不同，详见交付包 EXPERIMENTS.md。
