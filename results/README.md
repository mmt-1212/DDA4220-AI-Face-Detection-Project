# 项目实验结果

## 正式报告入口

优先查看 [DiFuse 正式交付包](../DiFuse_Code/README.md)、[报告实验索引](../DiFuse_Code/EXPERIMENTS.md) 和 [最终英文报告](../reports/final/DDA4220_Final_report.pdf)。

交付包保存提交时的代码、分类头、固定划分、分数和报告表格。历史文件中的 fusion 指正式模型 DiFuse。旧的三来源平均、单路输出与重训 RINE 不可直接替换报告的四来源正式主表。

## 保留的基础与消融证据

| 实验 | 路径 | 与正式报告的关系 |
| --- | --- | --- |
| Linear 与最终特征 MLP | [basic_linear_mlp](basic_linear_mlp/README.md) | 早期基线及期中衔接 |
| 多层模型与 RINE | [multilayer_six_20261203](multilayer_six_20261203/README.md) | 重训基线及结构对照 |
| 选层、归一化、轮次、阈值及训练策略 | [local_review_20261210](../local_review_20261210/README.md) | 正文与附录 A 的历史证据，含共用代码 |
| 单路跨生成器外测 | [external_generalization_20261215](external_generalization_20261215/README.md) | 外测及来源诊断历史结果 |
| 训练增强、原图明细与阈值复算 | [final_evidence_20261216](final_evidence_20261216/README.md) | 正式表格的历史来源，三来源旧均值应结合交付包重新核对 |
| 等量训练及官方 RINE 处理测试 | [planned_experiments_20261216](planned_experiments_20261216/README.md) | 部分为附录 B.2，官方 StyleGAN3 压缩测试用于附录 A，不能整目录视为废弃探索 |

## 正式附录

[正式附录 A、B 索引](appendix/README.md) 覆盖全部附录表格、图、训练方案和复现依赖。附录 A 沿用上表的正式证据目录。附录 B 的 M0–M4、基础协议、训练特征和外测特征已移入 appendix，等量联合训练继续保留在 planned_experiments_20261216。报告使用的附录材料均为正式部分。

## 独立探索

[【实验性探索，可删】](【实验性探索，可删】/README.md) 只收录未被正文及附录采用的路线、双模型组合和事后分析、旧复算及历史计划。旧版结果索引保存在 [历史快照](【实验性探索，可删】/historical_navigation/results__README.md)。
