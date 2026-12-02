# DDA4220 AI Face Detection Project

本项目以**模拟社交媒体图像处理后的检测鲁棒性**为主线：研究轻量模块能否减少压缩、缩放造成的性能下降，同时保留原图表现。未见生成器用于补充测试。研究计划见[期中后计划](期中后计划.md)，按模型查看实验请打开[results](results/README.md)，当前结果见[六组训练报告](reports/六组训练实验报告_20261202.md)。

## 当前进度

| 版本 | 实现与训练状态 | 结果入口 |
| --- | --- | --- |
| Linear | 第1／5／9组完成，3个种子，共9次训练及八条件测试 | [basic_linear_mlp](results/basic_linear_mlp/README.md) |
| 最终特征MLP | 第2／6／10组完成，3个种子，共9次训练及八条件测试 | [basic_linear_mlp](results/basic_linear_mlp/README.md) |
| 多层特征MLP | 第3／7／11组待实现、待训练 | [multi_mlp](results/multi_mlp/README.md) |
| RINE | 第4／8／12组待实现、待训练 | [RINE](results/RINE/README.md) |

已完成6组配置、18次训练。**双来源第1／2组用于处理鲁棒性主对照，单来源第5／6／9／10组用于跨生成器补充评估。** 后续第3／4组补齐主对照，其余组补齐来源留出测试；原定数据、训练和测试安排不变。

## 目录说明

```text
face_detection/               # 共用的模型、处理、训练与评估代码
scripts/                      # 六组批处理、独立核验、报告生成
results/
  README.md                   # 按模型查看结果
  basic_linear_mlp/           # 六组Linear／MLP对照实验，实际文件
    final_six_20261202/        # 本次分类头权重、配置、日志、指标和逐图预测；随仓库共享
  multi_mlp/                  # 待实现
  RINE/                       # 待实现
reports/                      # 可审核的实验报告
期中后计划.md                  # 后续目标、分工与时间线
数据划分说明.md                # 固定清单与单来源选图规则
tests/                        # 不依赖正式数据的自动检查
THIRD_PARTY_NOTICES.md         # 代码来源与第三方许可证说明
```

Linear和最终特征MLP共用实现、训练协议与汇总，因此六组实验合并保存在`results/basic_linear_mlp/`。其中实际存放权重、配置、日志和指标；多层MLP与RINE各保留独立目录用于后续实验。历史运行记录保持原样。

**本轮六组Linear／MLP实验结果随GitHub仓库共享。** 上传范围包括代码、计划、报告，以及`results/basic_linear_mlp/final_six_20261202/`中的分类头权重、配置、训练日志、逐种子指标、汇总表、逐图分数与预测、运行命令及核验记录。组员可以直接查看结果，不必先重新训练。

原始图片、数据集训练／验证／测试清单、CLIP预训练权重和特征缓存仍不上传，由组内另行共享。`.gitignore`已单独放行本轮完整结果目录，其余临时运行继续默认忽略。**代码、结果和报告按组内审核流程确认后提交。**

## 安装与本地输入

Python 3.10+。先安装适合电脑平台的PyTorch／torchvision，参见[官方安装说明](https://pytorch.org/get-started/locally/)，再在仓库根目录运行：

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

输入目录示例，实际路径可以通过命令行覆盖：

```text
data/main/
  train.csv
  val.csv
  test.csv
  ...图片文件...
weights/
  ViT-L-14.pt                 # 必需：原始OpenAI CLIP TorchScript权重
  fc_weights.pth              # 仅公开UnivFD分类头参照模式使用
cache/                       # 按条件提取的冻结CLIP特征
```

CLIP权重来自[OpenAI CLIP](https://github.com/openai/CLIP)，公开头参照来自[UnivFD](https://github.com/WisconsinAIVision/UniversalFakeDetect)。不随仓库分发这些权重；来源与许可文本见[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

CSV至少包含`path`（相对图片根目录）、`Target`（真人0／假图1）、`source`、`sha256`；保留已有`source_group_id`。主数据沿用`imdb_wiki`、`STARGAN`、`taming_transformer_VQGAN`，不重新随机划分。原分组含人工复核，不能替换成未经核验的分组规则。

组员沿用同版期中包的三份CSV，具体选图规则见[数据划分说明](数据划分说明.md)。

下面命令显式指定输入、缓存和输出位置。可用自己的目录替换`--data-root`、`--weights-dir`、`--feature-root`和`--out-root`；兼容已有`DDA4220_DATA_ROOT`、`DDA4220_WEIGHTS_DIR`、`DDA4220_OUT_ROOT`环境变量，最后一个指特征缓存根目录。

## 提取最终特征

```bash
python3 -m face_detection.extract_features --data-root data/main --weights-dir weights --out-root cache --device auto
```

`auto`按CUDA→MPS→CPU选择。MPS默认batch=8，内存不足时可加`--batch-size 4`；分类头在CPU训练。支持断点续跑，重用缓存前核验数据、权重、预处理和分片校验和。只试跑时可加`--pairs train/original --limit 16`，试跑输出与正式缓存隔离。

处理先于标准CLIP预处理。使用最终768维特征，不做L2归一化；Linear和MLP共用缓存。多层特征无法从最终768维缓存恢复，后续需要另外提取。

## 训练

在仓库根目录运行，示例为双来源训练：

```bash
python3 -m face_detection.train --head linear --task both --data-root data/main --weights-dir weights --feature-root cache --out-root results/basic_linear_mlp/manual
python3 -m face_detection.train --head mlp --task both --data-root data/main --weights-dir weights --feature-root cache --out-root results/basic_linear_mlp/manual
```

- `--task both/stargan/vqgan`分别为双来源、仅StarGAN假图来源、仅VQGAN假图来源；单来源训练及验证都排除另一假图来源。
- 默认`--augmentation mixed3`：每张图每个epoch等概率选择原图、JPEG80、宽高缩半之一；也支持仅`original/jpeg80/resize50`。本次18次训练全部使用mixed3，尚未做不同训练增强策略的对照。
- 默认种子0／1／2、100 epochs、batch=256、AdamW、lr=0.001、weight decay=0.0001。普通MLP为768→256→ReLU→1，Linear和MLP均使用BCE损失。
- 使用对应来源的三条件验证结果选择模型，再测试。两种模型的训练配置相同，没有分别开展超参数搜索。
- 输出在指定根目录的`<任务>/<模型>/<增强>/seed<编号>/`，默认拒绝覆盖已有运行。

## 六组实验一键运行

```bash
python3 scripts/run_six_groups.py --data-root data/main --feature-root cache --weights-dir weights --out-root results/basic_linear_mlp/final_six_new
python3 scripts/audit_six_groups.py --run-root results/basic_linear_mlp/final_six_new --data-root data/main --feature-root cache --weights-dir weights
python3 scripts/write_six_report.py --run-root results/basic_linear_mlp/final_six_new --output reports/六组训练实验报告.md
```

批处理先保存协议和输入／代码哈希，完成所有18次训练后统一测试并汇总。双来源模型测试全部来源；StarGAN单来源模型测试真人＋VQGAN，VQGAN单来源模型测试真人＋StarGAN。每次分别测试原图、JPEG90／80／70／60、宽高缩半、WebP80、缩半＋JPEG70。

核验脚本检查原图哈希、划分、保存模型的验证结果、逐图预测、指标与种子汇总。报告生成要求核验通过；报告解释文字针对当前主数据和统一设置，改变实验设计时应重新核对。

在其他电脑核验已有结果时，通过`--data-root`、`--feature-root`、`--weights-dir`指定本机路径；未指定则沿用原协议记录的路径。

## 评估与指标

报告先展示双来源模型的原图与八条件表现，关注八条件平均ACC、最差条件及处理降幅（原图ACC−处理后ACC）。跨生成器结果单独作为补充，不能把未见来源在原图上的低分也归因于图像处理。

单个模型评估示例：

```bash
python3 -m face_detection.evaluate --checkpoint results/basic_linear_mlp/manual/both/mlp/mixed3/seed0/head.pt --data-root data/main --weights-dir weights --feature-root cache --out-root results/basic_linear_mlp/evaluation/both_mlp_seed0
```

跨来源评估时选择相应权重，并指定`--test-source vqgan`或`--test-source stargan`。其余种子分别评估，再汇总：

```bash
python3 -m face_detection.summarize --run-root results/basic_linear_mlp/evaluation --output results/basic_linear_mlp/metrics_summary.csv
```

自动输出ACC、AP、ROC-AUC、平衡准确率、TPR、FPR、EER、类别数量和TP／TN／FP／FN，并保存逐图分数和预测。主指标为ACC，AP等用于补充解释；F1、Precision、FNR和TNR可由保存的混淆计数补算，不需重新训练。三个种子按均值和样本标准差汇总，不做预测集成。

AP／AUC／EER使用原始logit，逐图同时保存假图概率。时间记录区分分类头训练／推理与CLIP特征提取，不把缓存特征上的耗时当作端到端速度。

本次随仓库共享的完整输出位于[results/basic_linear_mlp/final_six_20261202](results/basic_linear_mlp/final_six_20261202/)，其中`runs/`按任务、模型、种子保存分类头权重、日志和逐图预测；统一配置为`protocol.json`，汇总为`metrics_summary.csv`，核验记录为`audit.json`。历史日志保留运行时的本机路径；重新运行时按自己的数据、权重和缓存位置传入CLI参数。

## 外部测试与后续开发

DFD／RR只用于附加测试。准备相同字段的`test.csv`，提取其特征后，直接评估现有模型：

```bash
python3 -m face_detection.extract_features --data-root data/external --weights-dir weights --out-root cache/external --pairs test/original --device auto
python3 -m face_detection.evaluate --data-root data/external --weights-dir weights --feature-root cache/external --checkpoint results/basic_linear_mlp/manual/both/mlp/mixed3/seed0/head.pt --test-source all --conditions original --out-root results/basic_linear_mlp/external/mlp_seed0
```

RR原图、转发版和重新数字化版分别准备测试清单，通过来源图ID配对，避免把已处理版本再次当作原图加工。DFD是视频人脸伪造，RR包含一般场景，分别解释结果。若需要公开UnivFD分类头参照，可用`--published-head`代替`--checkpoint`，单独标明权重来源。

接下来提取中间层特征、实现多层MLP与[RINE](https://github.com/mever-team/rine)，按原计划完成剩余18次训练及消融，优先检验处理后表现是否改善；来源留出与外部数据检查适用范围。新增多层接口需验证最终输出与现有CLIP一致，使用独立缓存记录层编号、维度和归一化方式。工作安排以[期中后计划](期中后计划.md)为准。
