# 多特征 MLP 与 RINE 六组主实验

第 3、4、7、8、11、12 组各跑三个种子。

- [实验报告](dda4220-multilayer-report.md)
- [六组指标总览](dda4220-six-groups-overview.csv)与[八条件指标](dda4220-eight-condition-metrics.csv)
- 六个完整 group ZIP 各含对应组的三个检查点、配置、训练日志、测试指标与逐图预测。第3组统一使用`group-03-both-multi_mlp.zip`；旧seed0/seed1分包内容已逐文件核验为完整包的子集，已去重。
- [运行记录与核验](run-provenance.zip)含实验协议、数据划分重建摘要和核验文件。
- [训练代码](dda4220-multilayer-training.zip)与[仓库补丁](dda4220-multilayer.patch)供复跑和审阅。
- [轮次与验证阈值复查](checkpoint_review_20261207/README.md)
- [完整消融补充与MPS基线对照](ablation_followup_20261210/README.md)

主实验、固定轮次复查和结构消融分别保留实际使用的代码与权重。不同轮次、不同消融配置的归档包有独有内容，不作为重复版本删除。
