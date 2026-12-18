# SDXL 和混合生成器训练

[结果摘要](runs/结果摘要.md) · [三种子均值和样本标准差](runs/summary_pct.csv) · [逐种子指标](runs/results.csv) · [核验记录](runs/audit.json)

固定 CelebA 真人，以 Fusion 比较 FLUX Dev 和 Pro 的等权平均 AUC。M4 将 M2 的 500 张 SD1.5 换成独立来源 SDXL。原图 AUC 从 23.67% 升至 42.13%，同时真人误报率从 8.67% 升至 34.67%。统一处理下 AUC 从 6.86% 升至 21.11%，误报率从 20.23% 升至 68.87%。

- bank 包含 1,500 行索引和三个视图的 Final、Layer19 原始特征。运行 `python extract.py check` 核验。
- runs 包含 15 份分数及训练索引、24 份新分类头权重和 2,160 行指标。M0 复用同级跨库实验的 E3 权重。results.csv 采用 0–1 比例，summary_pct.csv 采用百分数。
- [原始交接单](原始交接单.md) 记录各组抽样和评估定义。[运行环境](runs/run_environment.json) 记录提取时的代码和数据版本。
- 本目录中的脚本已将缓存路径改为相对脚本定位。在当前探索目录内另复制一份本子目录，保留 bank 并将副本中的 runs 改名备份，再在副本中依次执行 `python train_eval.py` 和 `python summarize.py`。使用现有缓存即可完成训练。
