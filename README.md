# DDA4220 AI Face Detection Project

本项目研究图像处理和生成器变化对 AI 人脸检测的影响。冻结 CLIP ViT-L/14，分别用最终特征和第 19 层特征训练 MLP，再用验证真人分数的中位数和四分位距标准化两路输出，等权平均后按验证真人 1% 误报预算判定。

## 期末实验入口

| 查看内容 | 文件 |
|---|---|
| 数据划分与评估协议 | [数据划分说明](数据划分说明.md) · [实验结果索引](results/README.md) |
| 双路分数融合 | [评分代码](local_review_20261210/asymmetry/layer_ablation/external_faces/fusion.py) · [逐种子指标](local_review_20261210/asymmetry/layer_ablation/external_faces/fusion_metrics.csv) |
| 跨生成器与图像处理 | [外部测试](results/external_generalization_20261215/README.md) · [选层与阈值分析](local_review_20261210/README.md) |
| 训练与复算 | [基线运行说明](#安装与本地输入) · [组员复算说明](DDA4220_跨生成器泛化研究_20261213/05_复算/复算说明.md) |

Fusion 分别用 StarGAN 或 VQGAN 训练，测试另一生成器、Palette 和 StyleGAN3。SD1.5 单独报告。主表仍需补齐 StyleGAN3 的 Fusion 结果和官方 RINE 直测。下方 RINE 为本组重训结果。

融合脚本依赖本地期中清单、特征缓存和两路第 100 轮权重。已有 CSV 可直接阅读。下方命令适用于 Linear 和最终特征 MLP。

## 基线实验归档

| 版本 | 实现与训练状态 | 结果入口 |
| --- | --- | --- |
| Linear | 第1／5／9组完成，3个种子，共9次训练及八条件测试 | [basic_linear_mlp](results/basic_linear_mlp/README.md) |
| 最终特征MLP | 第2／6／10组完成，3个种子，共9次训练及八条件测试 | [basic_linear_mlp](results/basic_linear_mlp/README.md) |
| 多层特征MLP | 第3／7／11组完成，3个种子，共9次训练及八条件测试 | [multi_mlp](results/multi_mlp/README.md) |
| RINE | 第4／8／12组完成，3个种子，共9次训练及八条件测试 | [RINE](results/RINE/README.md) |

四模型共12组配置、36次主要训练已归档；队友的固定轮次、阈值和结构消融也已归档。主实验使用同一冻结CLIP、数据划分和图像处理协议；完整RINE包含监督对比损失，普通MLP使用BCE。DFD／RR新增模型的附加测试尚未归档。

- [Linear／最终特征MLP报告](reports/六组训练实验报告_20261202.md)
- [多层MLP／RINE报告与结果](results/multilayer_six_20261203/README.md)
- [12月10日消融与轮次／阈值补充](results/multilayer_six_20261203/ablation_followup_20261210/README.md)
- [早期轮次与阈值诊断](results/multilayer_six_20261203/checkpoint_review_20261207/README.md)
- [本组补充实验：六份报告、选层结果与下一步计划](local_review_20261210/README.md)

根目录`face_detection/`命令目前提供Linear／最终特征MLP接口。多层主实验实现保存在归档中的代码ZIP和patch；本组补充实验还保留了`local_review_20261210/source/`代码快照。复跑使用对应目录的代码与说明。

## 目录说明

```text
face_detection/               # 共用的模型、处理、训练与评估代码
scripts/                      # 六组批处理、独立核验、报告生成
results/
  README.md                   # 按模型查看结果
  external_generalization_20261215/  # 外部测试汇总
  basic_linear_mlp/           # 六组Linear／MLP对照实验，实际文件
    final_six_20261202/        # 本次分类头权重、配置、日志、指标和逐图预测；随仓库共享
  multi_mlp/                  # 多层MLP结果索引
  RINE/                       # RINE结果索引
  multilayer_six_20261203/    # 队友多层主实验、权重、代码包和补充消融
local_review_20261210/         # 补充实验代码、六份报告、指标与必要配图
reports/                      # 原六组实验报告
reports/plans/                # 历史计划与备选方案
数据划分说明.md                # 固定清单与单来源选图规则
tests/                        # 不依赖正式数据的自动检查
THIRD_PARTY_NOTICES.md         # 代码来源与第三方许可证说明
```

Linear和最终特征MLP共用实现、训练协议与汇总，六组实验保存在`results/basic_linear_mlp/`。多层MLP与RINE的实际实验包集中保存在`results/multilayer_six_20261203/`，按模型目录提供索引。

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
- 默认`--augmentation mixed3`：每张图每个epoch等概率选择原图、JPEG80、宽高缩半之一；也支持仅`original/jpeg80/resize50`。12月2日的18次训练全部使用mixed3；后续Linear增强对照见[补充报告E3](local_review_20261210/reports/03_数据来源与增强对照.md)。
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

## 历史计划

[期中后计划](reports/plans/期中后计划.md) · [期末实验方案](reports/plans/期末实验方案.md)。两份文档保留当时的备选方案，完成情况见实验结果索引。
