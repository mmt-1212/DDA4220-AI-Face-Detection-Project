# 项目实验结果

| 实验目录 | 内容 | 状态 |
| --- | --- | --- |
| [未见生成器外测特征](unseen_generator_test_features_20261218/README.md) | StyleGAN3、FLUX.1 Dev、FLUX.1 Pro、SDXL 共 2,224 张假图的 O/U 双视图 Final 与 Layer19 特征 | 仅供测试 |
| [SD1.5 训练特征补包](sd15_e3_train_features_20261217/README.md) | 1,500 张旧版训练假图的 E3 三视图 Final 与 Layer19 特征 | 已与 500 张测试图核对隔离 |
| [12 月 17 日双向跨库实验 v2](cross_domain_v2_20261217/README.md) | A、B 组 E0–E3 的真人来源与训练处理对照，含 Fusion、单路与 Palette 补测 | 两个方向、三个种子均完成 · [缓存、分数与 E3 复现](cross_domain_v2_20261217/replay/README.md) |
| [期末报告补充与复算](final_evidence_20261216/README.md) | Fusion 四种增强、五组消融、阈值对照和附录 A1–A4 | 新增 30 个分类头，逐图复核完成 |
| [双路分数融合](../local_review_20261210/asymmetry/layer_ablation/external_faces/fusion_metrics.csv) | Final、L19 与 Fusion 的逐种子指标 | [StyleGAN3 同批结果已补](planned_experiments_20261216/README.md#同批-fusion) |
| [basic_linear_mlp](basic_linear_mlp/README.md) | Linear与最终特征MLP六组对照，第1／2／5／6／9／10组 | 18次训练及八条件测试已完成 |
| [multi_mlp](multi_mlp/README.md) | 多层特征MLP，第3／7／11组 | 9次训练及八条件测试已归档 |
| [RINE](RINE/README.md) | 多层特征RINE，第4／8／12组 | 9次训练及八条件测试已归档 |
| [多层实验归档](multilayer_six_20261203/README.md) | 六组多层主实验的实际结果包、训练代码与核验 | 已归档 |
| [12月10日补充](multilayer_six_20261203/ablation_followup_20261210/README.md) | 基线同规则阈值、固定轮次、最后一层MLP、RINE融合／损失消融 | 已归档 |
| [本组补充分析](../local_review_20261210/README.md) | 六份报告、阈值/评分融合/训练策略/CLIP选层对照与后续任务 | 代码、指标与必要配图已共享 |
| [12 月 15 日单路跨生成器外测](external_generalization_20261215/README.md) | 邻层对照、外部八条件、独立真人池、StyleGAN3 盲测与质量校准 | 已完成 |
| [12 月 16 日期末补充实验](planned_experiments_20261216/README.md) | 等量联合训练、第 19 层增强消融、同批 Fusion 与官方 RINE 八条件外测 | 已完成并复算 |

```text
results/
  basic_linear_mlp/
    README.md
    final_six_20261202/       # 本次实际文件：协议、指标、核验、权重及日志
  multi_mlp/README.md         # 多层MLP索引
  RINE/README.md              # RINE索引
  multilayer_six_20261203/    # 多层模型实际文件与队友补充实验
```

Linear与最终特征MLP是一套共同协议下的对照实验，合并保存在`basic_linear_mlp/final_six_20261202/`。多层MLP与RINE保留队友原有实验包结构，集中保存在`multilayer_six_20261203/`；两个模型目录只提供对应组的入口。结果包含分类头权重、配置、日志和指标；复跑多层模型使用归档中的代码ZIP或patch，根目录公共代码目前仍为Linear／最终特征MLP版本。原始图片、CLIP预训练权重和特征缓存由组内另行共享。

- [六组训练报告](../reports/六组训练实验报告_20261202.md)
- [期中后计划](../reports/plans/期中后计划.md)
- [运行方法](../README.md)
