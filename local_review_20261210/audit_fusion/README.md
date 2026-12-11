# 实现核验与评分融合

结果说明见[报告01](../reports/01_实现核验与评分融合.md)。本目录保存实现核验、原结果复算和Linear＋RINE评分融合的代码与输出；`figures/`保存分数分布图，`official_rine/`用于官方模块对齐。

在审查仓库根目录运行：

```sh
python3 local_review_20261210/audit_fusion/check_implementation.py
python3 local_review_20261210/audit_fusion/diagnose.py
python3 local_review_20261210/audit_fusion/check_fusion.py
```

`diagnose.py`还为其他实验提供指标与验证阈值函数。`diagnostic_*.csv`为原模型核验，`fusion_*.csv`为评分融合；`../followup/calibration_*.csv`包含更完整的七规则阈值对照。
