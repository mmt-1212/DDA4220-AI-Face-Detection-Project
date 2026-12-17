# A 机 StarGAN → VQGAN 和 SD1.5，12 月 17 日阶段交接
第一包 StarGAN_E0_original.zip 含 E0 原图 O 的三种子结果、31,500 行逐图分数、校准表及 6 份第 100 轮分类头 state_dict。IMDB 2,000，VQGAN 1,000，SD1.5 500。Fusion 平均 FPR 0.15%，VQGAN TPR 63.13%，SD1.5 TPR 36.40%。尚未完成双机 16 张互验，作为试跑结果。后续若有 E0/E1 合包，以合包为准，勿重复计数。
## YCX 接续
- 对齐两机的 16 张图片 ID、U 解码 RGB 哈希和两路特征。A 机 FFHQ 分片 0–2 已核验 1,107 张候选，尚未划分。按 v2 补齐去重后的 1,250 张，排除历史 100 张进入独立测试，锁定共享清单。
- 按 v2 跑 E2/E3，保留 750 IMDB，补 750 FFHQ，配同批 1,500 StarGAN。FFHQ 留出 500。CelebA 1,000 人各一张，锁定后再测。两库都需对 E0–E3 做 O/U 测试。
- 两路均为 Linear → 256 → ReLU → 1。Final 原始 768 维，Layer19 取索引 18 的 1024 维向量归一化后乘 18。每路按 calibration.csv 的 median 和 iqr 标准化后取均值得到 Fusion。分数达到对应阈值判假，外部数据不重新校准。
