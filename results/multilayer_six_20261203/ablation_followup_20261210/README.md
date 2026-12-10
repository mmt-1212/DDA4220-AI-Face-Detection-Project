# DDA4220 消融补充实验

基线同规则阈值、固定轮次与阈值组合、最后一层 MLP、RINE 两因素消融均已完成。下列 ACC 为三个种子、八个测试条件的平均，双来源结构对照的主比较条件为 WebP80 与缩半加 JPEG70。

## 实验一 · 基线同规则阈值

从已归档的历史 MPS 特征恢复 12 个基线 run 的 54,000 条逐图验证 logit，并核验 14 个条件的原始缓存契约。使用原基线测试分数比较同一验证阈值规则。保持原验证判定的下边界规则下，最终特征 MLP 的 ACC 为 StarGAN → VQGAN 70.60%、VQGAN → StarGAN 73.06%。多层模型仍保留其当前 CPU 特征环境。

- [基线逐图验证 logit](baseline_mps_validation_scores.csv.gz) · [阈值](baseline_mps_validation_thresholds.csv) · [来源与核验](mps_replay_provenance.json)
- [逐种子和逐条件指标](baseline_matched_mps_metrics.csv) · [基线总览](baseline_matched_mps_overview.csv) · [与多层模型的同规则配对差值](matched_threshold_paired_deltas.csv)

## 实验二 · 固定第 100 轮与阈值下边界

| 组 | 第 100 轮中点 ACC | 第 100 轮下边界 ACC |
| --- | ---: | ---: |
| 7 · StarGAN → VQGAN，多层 MLP | 66.79% | 70.58% |
| 8 · StarGAN → VQGAN，RINE | 66.76% | 69.91% |
| 11 · VQGAN → StarGAN，多层 MLP | 68.17% | 81.49% |
| 12 · VQGAN → StarGAN，RINE | 72.62% | 85.23% |

下边界阈值只使用验证集确定，保持同一批验证样本的判定。原中点指标已逐项复现，主实验保留原协议。

- [逐种子和逐条件结果](epoch100_threshold_metrics.csv) · [总览](epoch100_threshold_overview.csv) · [第 100 轮逐图验证 logit](epoch100_validation_scores.csv.gz)

## 实验三和四 · 结构消融

最后一层 MLP 共 9 次训练，新增三个 RINE 配置共 27 次训练。每次均跑 100 轮，沿用主实验的验证集选轮和阈值规则。第 24 层 MLP 的跨来源 ACC 为 71.10% 和 73.92%，全层 MLP 为 66.86% 和 68.07%。全层 MLP 在 StarGAN → VQGAN 的 AP 仍较高。RINE 的学习融合在跨来源 ACC 上未显示一致增益。等权融合保留相同初始化流程，冻结并旁路 6,144 个层权重参数。

- [完整指标](ablation_metrics.csv) · [总览](ablation_overview.csv) · [配对种子差值](ablation_paired_deltas.csv) · [原 RINE 权重相对初始化](rine_selected_weights_vs_init.csv)
- [第 24 层 MLP 权重](last_layer_mlp-selected-checkpoints.zip) · [学习融合加 BCE](rine_learned_bce-selected-checkpoints.zip) · [等权融合加 BCE](rine_uniform_bce-selected-checkpoints.zip) · [等权融合加对比损失](rine_uniform_supcon-selected-checkpoints.zip)

## 基线固定轮次与 MPS 对照

两个跨来源方向各以三个种子重跑最终特征 MLP，保留第 1、5、10、25、50、100 轮。六次都复现了原选轮次，分类头训练仍在 CPU。跨环境对照覆盖五个条件的 1,280 对特征，逐条件最低余弦相似度均高于 0.9999999。该对照同时包含设备和软件版本差异。归档特征留作组内复跑。

- [固定轮次指标](fixed_baseline_mps_metrics.csv) · [总览](fixed_baseline_mps_overview.csv) · [复跑核验](fixed_baseline_replay_audit.csv)
- [StarGAN 基线权重](fixed-baseline-stargan-checkpoints.zip) · [VQGAN 基线权重](fixed-baseline-vqgan-checkpoints.zip)
- [测试特征比较](mps_cpu_test_feature_comparison.csv) · [验证特征比较](mps_cpu_val_feature_comparison.csv) · [完整复跑代码](mps_and_ablation_reproducibility_code.zip) · [文件校验](SHA256SUMS.txt)
