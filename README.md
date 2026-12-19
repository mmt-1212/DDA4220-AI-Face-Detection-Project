# DiFuse

冻结 CLIP ViT-L/14，分别用最终投影与第 19 层特征训练分类器，将两路分数标准化后等权融合，再用源域验证真人确定判定阈值。

## 正式交付

| 内容 | 入口 |
| --- | --- |
| 正式代码、模型权重、固定划分、逐图分数及离线核验 | [DiFuse_Code](DiFuse_Code/README.md) |
| 报告与结果表的对应关系 | [实验索引](DiFuse_Code/EXPERIMENTS.md) |
| 最终英文报告 | [DDA4220_Final_report.pdf](reports/final/DDA4220_Final_report.pdf) |
| 正式表格 | [报告表格](DiFuse_Code/results/report_tables/) |
| 分类头来源与校验值 | [权重清单](DiFuse_Code/WEIGHTS.csv) |
| 历史基础实验 | [结果索引](results/README.md) |
| 正式附录 A、B 及完整复现证据 | [正式附录索引](results/appendix/README.md) |
| 非主线探索 | [【实验性探索，可删】](results/【实验性探索，可删】/README.md) |

正式交付包按 2026 年 12 月 19 日提供的 DiFuse_Code.zip 原样展开，排除 macOS 资源分叉文件。请从 DiFuse_Code 目录按其 README 安装依赖并运行 verify.py。根目录 face_detection、scripts 和 tests 保留早期基线实现，不能代替 DiFuse 交付包的双路实现。

## 报告主线

1. 期中比较图像处理与数据增强，已见生成器上的排序指标接近上限。
2. 期末改用单生成器训练，研究跨生成器迁移。
3. 用本地重训 RINE 区分阈值偏移与真假分数重叠。
4. 研究中间层、归一化、固定轮次及双路融合，另做阈值与增强对照。
5. 按固定样本比较原图及处理后检测，发布模型与本地重训模型分开报告。

主表纳入四个合成来源，不能继续沿用旧的三来源均值。验证集 1% 规则不保证测试误报率也是 1%。交付包说明了历史复算与报告数字之间的差异，核对时以最终报告及相应表格为准。

## 附录与探索边界

最终报告正文与全部附录共同构成正式交付。附录 A 的基线、分来源、选层、增强、阈值和处理测试保留原正式路径。附录 B 的 M0–M4、等量联合训练及复现所需的模型、分数、索引、特征和代码全部归为正式证据。

[正式附录索引](results/appendix/README.md) 按 A.1–A.4、B.1–B.2 列出对应文件。M0–M4 与三个依赖目录已从可删区整体移入 results/appendix/，B.2 原始结果继续保留在 results/planned_experiments_20261216/。正式包内的 Table_B1.csv 和 Table_B_models.csv 与完整证据配套保留。

【实验性探索，可删】只保留报告正文与附录均未采用的事后分析、旧方案和历史计划，不再包含上述附录材料。

## 历史材料

旧版首页和结果索引保留在 [历史导航快照](results/【实验性探索，可删】/historical_navigation/)，历史计划移入 [独立归档](results/【实验性探索，可删】/historical_plans/)。这些材料保留实验发生时的记录，不能作为当前正式结果入口。
