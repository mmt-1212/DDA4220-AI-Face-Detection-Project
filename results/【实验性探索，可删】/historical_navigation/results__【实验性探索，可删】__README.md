# 探索性实验

正式实验以 2026 年 12 月 16 日的提交 6802f0a 为分界。此目录汇集后续探索，正式报告与演示均可独立使用基础实验。

| 目录 | 内容 |
|---|---|
| [探索性实验报告](review_20261218/DDA4220_探索性实验报告.md) | [复核材料](review_20261218/) 含双模型融合、逐图错误重叠、配对 Bootstrap 区间及复算脚本 |
| [SDXL 和混合训练](sdxl_M0-M4_20261218/README.md) | M0–M4 三种子结果、分数、权重和 1,500 张 SDXL 的三视图训练特征 |
| [跨库实验](cross_domain_v2_20261217/README.md) | E0–E3 双向对照和 [复现缓存](cross_domain_v2_20261217/replay/README.md) |
| [SD1.5 训练特征](sd15_e3_train_features_20261217/README.md) | 1,500 张训练图的三视图特征 |
| [外测特征](unseen_generator_test_features_20261218/README.md) | 2,224 张 StyleGAN3、FLUX 和 SDXL 的 O/U 特征 |

复现时保留四个同级目录。旧脚本使用的三组缓存路径已由 results/ 下移至本目录，原布局可在提交 a66a076 中查阅。
