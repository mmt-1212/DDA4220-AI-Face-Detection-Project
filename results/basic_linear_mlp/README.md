# Linear与最终特征MLP对照实验

**已完成第1／2／5／6／9／10组，每组种子0／1／2，共18次训练及八条件测试。** 第1／2组比较图像处理鲁棒性；第5／6／9／10组补充检查跨生成器适用范围。两种模型共用实现与训练协议，作为一套实验管理。

- Linear：最终768维CLIP特征→1，769个可训练参数。
- MLP：相同特征→256→ReLU→1，197,121个可训练参数。
- [共用结构与训练实现](../../face_detection/)、[运行方法](../../README.md)。

## 本次实验文件

所有实际文件保存在[final_six_20261202](final_six_20261202/)：

```text
final_six_20261202/
  protocol.json             # 统一训练配置、数据和代码哈希
  metrics_summary.csv       # 48行：6组配置×8种测试条件
  audit.json                # 独立核验记录
  status.json               # 完成状态
  run.log                   # 原始运行日志
  commands.jsonl            # 运行时命令记录
  runs/
    both/{linear,mlp}/mixed3/seed{0,1,2}/
    stargan/{linear,mlp}/mixed3/seed{0,1,2}/
    vqgan/{linear,mlp}/mixed3/seed{0,1,2}/
```

| 训练与测试安排 | Linear | MLP |
| --- | --- | --- |
| 双来源→双来源 | [第1组](final_six_20261202/runs/both/linear/mixed3/) | [第2组](final_six_20261202/runs/both/mlp/mixed3/) |
| StarGAN→VQGAN | [第5组](final_six_20261202/runs/stargan/linear/mixed3/) | [第6组](final_six_20261202/runs/stargan/mlp/mixed3/) |
| VQGAN→StarGAN | [第9组](final_six_20261202/runs/vqgan/linear/mixed3/) | [第10组](final_six_20261202/runs/vqgan/mlp/mixed3/) |

每个种子目录包含`head.pt`、`config.json`、`history.csv`、`costs.json`及`evaluation/`（逐图预测、指标和评估设置）。

- [完整报告](../../reports/六组训练实验报告_20261202.md)
- [统一配置](final_six_20261202/protocol.json)
- [完整指标CSV](final_six_20261202/metrics_summary.csv)
- [核验记录](final_six_20261202/audit.json)

本次完整实验文件随GitHub共享，包括18份分类头权重、配置、日志、指标、逐图预测和核验记录。历史日志中的旧路径不改写；重新运行时使用自己电脑上的数据和缓存路径。原始图片、数据集清单、CLIP预训练权重和特征缓存不随结果提交。
