# 数据捷径与校准补充实验

先看[简短报告](../reports/03_数据来源与增强对照.md)。所有数据图片与历史CLIP缓存保留原位置。

本目录新增三类结果：12,000张图的来源差异审查；四模型36个权重的七种验证阈值规则对照；使用已有CLIP缓存完成的12次Linear头训练（原图/JPEG80各两个方向、三个种子）。主实验结果保持原样。

复跑命令（在审查仓库根目录）：

```sh
python3 local_review_20261210/followup/audit_data.py
python3 local_review_20261210/followup/calibrate_all.py
python3 local_review_20261210/followup/jpeg_control.py
python3 local_review_20261210/followup/verify_followup.py
```

`jpeg_control.py`遇到已有训练目录会停止，避免覆盖结果。重新训练请先更换输出目录。

`calibration_*.csv`为已有权重的规则比较；`jpeg_control_*.csv`为训练视图对照。CSV比例均为0—1；报告表格为百分数。本地权重、配置与100轮日志保存在`jpeg_control_runs/`，不随此次补充材料上传。所有协议在相应评估前写入`*_protocol.json`。未实现AAAI论文的目标域KDE校准。
