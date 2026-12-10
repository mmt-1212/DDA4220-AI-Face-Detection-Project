# DDA4220 检查点与验证阈值复查

2026 年 12 月 7 日补充实验。18 次原训练均完整运行 100 轮。复查保留原主表，并单列固定轮次和阈值敏感性结果。

| 跨生成器实验 | 原选轮次 ACC | 第 100 轮 ACC | 原权重与验证阈值下边界 ACC |
| --- | ---: | ---: | ---: |
| StarGAN → VQGAN，多层 MLP | 66.86% | 66.79% | 70.76% |
| StarGAN → VQGAN，RINE | 67.30% | 66.76% | 70.59% |
| VQGAN → StarGAN，多层 MLP | 68.07% | 68.17% | 69.94% |
| VQGAN → StarGAN，RINE | 69.38% | 72.62% | 73.46% |

以上为三个种子、八个测试条件的均值。阈值下边界仅依据验证集计算，保持验证判定一致。

- [训练日志核对总览](training_audit.csv)、[固定轮次指标总览](fixed_epoch_overview.csv)、[阈值复查总览](threshold_overview.csv)
- [完整复查包](dda4220-checkpoint-review.zip)，含逐条件指标、90,000 条验证分数、CLIP 输出一致性验证和复跑代码。
- [代码补丁](dda4220-checkpoint-followup.patch)，应用在原多层训练代码之上。
- 第 7、8、11、12 组按种子各存一个 ZIP，共 12 个 ZIP。每个包包含第 1、5、10、25、50、100 轮，共 72 个权重文件。[SHA-256 清单](SHA256SUMS.txt)
