# 正式附录证据

本目录及下表所列历史结果共同支撑最终报告的全部附录。附录 A、附录 B 与正文均属于正式交付范围，不属于【实验性探索，可删】。本次没有修改实验数值或重跑训练。

## 附录 A

| 报告部分 | 正式证据入口 |
| --- | --- |
| A.1 本地重训对照与表 A1 | [交付包外测](../../DiFuse_Code/results/01_main/external/) 和 [历史补充](../final_evidence_20261216/README.md) |
| A.2 分来源结果与表 A2–A3 | [正式表格](../../DiFuse_Code/results/report_tables/) 和 [逐种子原图结果](../final_evidence_20261216/original_by_seed.csv) |
| A.3 选层、归一化、轮次、图 A1 与表 A4 | [选层记录](../../local_review_20261210/asymmetry/layer_ablation/) 和 [报告第六部分](../../local_review_20261210/reports/06_选层归一化与轮次消融.md) |
| A.4.1 已见生成器增强、WebP80、图 A2 与表 A5 | [交付包增强结果](../../DiFuse_Code/results/05_augmentation/) 和 [期中权重](../../DiFuse_Code/weights/midterm/) |
| A.4.2 Fusion 训练增强与表 A6 | [增强结果](../final_evidence_20261216/augmentation_summary_pct.csv) 和 [正式表格](../../DiFuse_Code/results/report_tables/Table_A6.csv) |
| A.4.3 图像处理、图 A3 与表 A7 | [处理结果](../final_evidence_20261216/processing_summary_pct.csv)、[官方 RINE 处理测试](../planned_experiments_20261216/official_rine_metrics.csv) 和 [正式表格](../../DiFuse_Code/results/report_tables/Table_A7.csv) |

这些目录原已位于正式部分，保持原位置与引用，避免重复复制、丢失对应代码或改变复现路径。表号以最新最终 PDF 为准，历史 README 的旧表号仅作溯源。

## 附录 B

| 目录 | 正式用途 |
| --- | --- |
| [sdxl_M0-M4_20261218](sdxl_M0-M4_20261218/README.md) | B.1 与表 B1 的五组训练、逐种子结果、分数、分类头和 SDXL 特征 |
| [cross_domain_v2_20261217](cross_domain_v2_20261217/README.md) | M0 复用的 E3 模型、真人与处理协议、固定划分、训练和测试特征及共用复现代码 |
| [sd15_e3_train_features_20261217](sd15_e3_train_features_20261217/README.md) | M2 所需 SD1.5 训练特征和索引 |
| [unseen_generator_test_features_20261218](unseen_generator_test_features_20261218/README.md) | B.1 的 FLUX、SDXL 等外测特征和固定索引 |
| [等量联合训练](../planned_experiments_20261216/README.md#等量联合训练) | B.2 的单源与双源等量对照 |
| [附录 B 表格](../../DiFuse_Code/results/report_tables/Table_B1.csv) 和 [模型定义](../../DiFuse_Code/results/report_tables/Table_B_models.csv) | 随正式代码包提交的报告表格 |

上面四个目录从探索区整体移入本目录，保留同级布局。M0–M4 会直接读取其余三个目录，因此模型、代码、权重、分数、索引和缓存作为一个完整的正式依赖组保留。基础协议同时包含未被报告逐项展示的控制组，支持材料保留不等于将每个控制组都宣称为报告结论。

## 来源及完整性

[迁移清单](正式附录迁移清单_20261219.csv) 记录 159 个文件的原位置、现位置、字节数和 SHA-256。完整材料约 204.6 MB，移动前后逐文件核验。数值与权重保持原样。

交付包仍保留提供时的原始文件。其 EXPERIMENTS.md 中的 “tables only” 指该独立 ZIP 的覆盖范围；完整附录 B 的模型与缓存现由本目录补充，不需要从可删目录读取。

部分重新提取特征的历史脚本仍依赖原始图片、外部 CLIP 权重及原工作区配置，路径条件见各原说明。归档中的事后分析如需读取这些正式依赖，入口已同步指向本目录。
