# 期末报告补充实验与复算（2026-12-16）

本目录补齐五种特征方案、阈值规则、Fusion 训练增强和分方向明细。主结果使用与此前[锁定外测](../planned_experiments_20261216/)相同的第 100 轮 Final 和 L19 权重。固定 500 张 StyleGAN3，外测采用 2,000 张主测试真人。各方向先按来源等权、再按种子等权。

## Fusion 训练增强

两方向各使用同一组 1,500 张真人和本方向的 1,500 张假图，训练种子 0、1、2，100 轮，CLIP 冻结。四个输入方案、两个方向、两个分支、三个种子共 48 个分类头。复用 12 个 mixed3 头和 6 个仅原图的 L19 头，新增 30 个。各方案独立按三视图验证真人的中位数及四分位距标定两路分数，等权融合。每种验证视图的误报上限为 1%，取三个门槛的最大值。测试时固定阈值。

| 训练输入 | AUC | ACC | 运行 TPR | 运行 FPR | 测试 FPR ≤ 1% 时的 TPR |
|---|---:|---:|---:|---:|---:|
| 原图 | 98.45 | 86.04 | 59.36 | 0.62 | 77.49 |
| JPEG80 | 96.15 | 73.92 | 23.21 | 0.73 | 54.48 |
| 缩半 | 94.95 | 81.30 | 45.68 | 0.89 | 53.50 |
| mixed3 | 98.50 | 91.30 | 78.82 | 2.47 | 73.55 |

表内单位为百分比，两个内部迁移方向、三种子、八条件等权。低误报 TPR 从测试 ROC 读取，只用于诊断排序。混合训练在各自固定门槛下检出更多假图，同时增加真人误报。按相同低误报上限比较，原图方案的召回更高。JPEG60 下 mixed3 的误报达到 10.53%。

## 阈值与来源

相同的 mixed3 Fusion 分数下，从验证准确率最大改为验证真人 1% 规则，内部平均召回从 14.40% 升至 78.82%，误报从 0.02% 升至 2.47%。本地 RINE 复用了按验证集选轮的逐图预测，五种阈值均重新计算，包括零阈值。与使用 ProGAN 四类发布权重的 RINE 单独报告。

三来源原图主表分别用反向生成器、Palette 和 StyleGAN3。A 组 Fusion 用 StarGAN 训练，B 组用 VQGAN 训练。三来源平均召回为 75.82% 和 99.06%。SD1.5 原图补充测试为 36.40% 和 13.53%。两组均不将 SD1.5 或商业混合样本计入主表。消融仅对反向生成器与 Palette 两种来源等权，再对两个方向等权。Linear 和全层平均 MLP 由验证集选轮，Final、L19 和 Fusion 固定第 100 轮。分组内对比可排除选轮差异。

## 复核与文件

在本目录执行 `python summarize.py`，只需 Python 3.10 以上的标准库，即可从三张逐种子表重建四张汇总表。汇总文件以 `_pct.csv` 结尾，指标为百分比，变化量为百分点，阈值保持原始分数尺度。其他 CSV 的率为 0 到 1 的比例。F1 从每个种子、来源的 TP、FP、FN 计算后平均。

- [逐种子原图结果](original_by_seed.csv) 与 [主表、消融、A1、A2](original_summary_pct.csv)。A1 使用 SD1.5 和 Palette，A2 分来源列出所有五种方法。
- [历史模型重评](archived_replay.csv) 和 [逐条件新指标](internal_metrics.csv)。训练方向对应 test 列中的另一种生成器。固定模型更改阈值时，行数会增加，独立测试图像数量保持不变。
- [阈值明细及 A3](threshold_summary_pct.csv)、[增强对照](augmentation_summary_pct.csv)、[分方向与原图差值 A4](processing_summary_pct.csv)。
- [训练记录](training_heads.csv)、[校准参数](calibration.csv) 和 [逐图复验摘要](verification.json)。对 192 组共 576,000 条测试记录校验样本集合、融合计算、阈值判定及 ROC。与此前同权重评估重叠的 96 组混淆计数全部一致。
- 此目录只提交汇总所需的指标、脚本及校验记录。重训和逐图核验还需本地特征、分类头及原始预测缓存。未上传原始人脸、身份清单和逐图分数。


## 完整工作区中的执行顺序

从项目工作区根目录运行下列命令。训练依赖 PyTorch、NumPy、scikit-learn 及项目的 CLIP 环境。脚本使用本地缓存版 face_detection，亦可使用仓库 local_review_20261210/source 下的实现。DDA_WORKSPACE 可指定工作区根目录。脚本将项目通用辅助函数集中到同一文件，沿用原始训练设置。

1. `python output/final_evidence_20261216/train_controls.py` 读取 tmp/ablation_rerun 下的 data、cache、weights，以及 output 中前两轮实验的训练清单和复用分类头。
2. `python output/final_evidence_20261216/replay.py` 读取 12 月 2 日的 Linear、12 月 3 日的多层模型原始预测及 12 月 11 日的验证阈值。先校验每个条件的 3,000 张测试图。
3. `python output/final_evidence_20261216/verify.py` 使用上一步的逐图分数、测试集和 tmp/final_report/internal_matched.csv 复核判定。
4. `python output/final_evidence_20261216/summarize.py` 重算四张汇总表。仓库中的 original_by_seed.csv 已整合固定测试清单的原图结果。
