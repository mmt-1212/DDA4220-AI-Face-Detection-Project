# 多层特征MLP实验

**状态：已完成并归档。** 对应期中后计划第3／7／11组，各三个种子，共9次主要训练及八条件测试。

读取CLIP各层特征，线性投影后等权平均，再使用ReLU与输出层分类。

- [主实验报告](../multilayer_six_20261203/dda4220-multilayer-report.md)
- 主实验包：[双来源第3组](../multilayer_six_20261203/group-03-both-multi_mlp.zip)、[StarGAN第7组](../multilayer_six_20261203/group-07-stargan-multi_mlp.zip)、[VQGAN第11组](../multilayer_six_20261203/group-11-vqgan-multi_mlp.zip)
- [最后一层对照、固定轮次及阈值补充](../multilayer_six_20261203/ablation_followup_20261210/README.md)
- [多层训练代码包](../multilayer_six_20261203/dda4220-multilayer-training.zip)

实际结果保留在队友原归档目录，本目录提供入口。复跑需要重新提取或另行取得中间层缓存，最终768维特征不能恢复多层信息。
