# DDA4220 消融补充实验

## 实验二 · 固定第 100 轮与阈值下边界

| 组 | 第 100 轮中点 ACC | 第 100 轮下边界 ACC |
| --- | ---: | ---: |
| 7 · StarGAN → VQGAN，多层 MLP | 66.79% | 70.58% |
| 8 · StarGAN → VQGAN，RINE | 66.76% | 69.91% |
| 11 · VQGAN → StarGAN，多层 MLP | 68.17% | 81.49% |
| 12 · VQGAN → StarGAN，RINE | 72.62% | 85.23% |

数值为三个种子、八种测试条件的平均。下边界阈值只使用验证集确定，并保持同一批验证样本的判定。原中点指标已逐项复现，主实验结果维持原协议。

- [逐种子与逐条件结果](epoch100_threshold_metrics.csv)
- [第 100 轮逐图验证 logits](epoch100_validation_scores.csv.gz)
- [复跑代码与说明](ablation_reproducibility_code.zip)
