# 项目实验结果

**主线是图像处理鲁棒性：第1—4组为双来源主对照，第5—12组为来源留出补充评估。** 表中组别、训练安排及结果均保持不变。

| 实验目录 | 内容 | 状态 |
| --- | --- | --- |
| [basic_linear_mlp](basic_linear_mlp/README.md) | Linear与最终特征MLP六组对照，第1／2／5／6／9／10组 | 18次训练及八条件测试已完成 |
| [multi_mlp](multi_mlp/README.md) | 多层特征MLP，第3／7／11组 | 待实现、待训练 |
| [RINE](RINE/README.md) | 多层特征RINE，第4／8／12组 | 待实现、待训练 |

```text
results/
  basic_linear_mlp/
    README.md
    final_six_20261202/       # 本次实际文件：协议、指标、核验、权重及日志
  multi_mlp/README.md         # 后续实验
  RINE/README.md              # 后续实验
```

实验文件直接放在对应目录。Linear与最终特征MLP是一套共同协议下的对照实验，因此合并管理；公共代码继续保留在`face_detection/`。本轮`basic_linear_mlp/final_six_20261202/`的完整结果随GitHub共享，包括分类头权重、配置、日志、指标和逐图预测。原始图片、数据集清单、CLIP预训练权重和特征缓存仍由组内另行共享，其他临时运行默认不入库。

- [六组训练报告](../reports/六组训练实验报告_20261202.md)
- [期中后计划](../期中后计划.md)
- [运行方法](../README.md)
