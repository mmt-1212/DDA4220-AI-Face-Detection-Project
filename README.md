# DDA4220 AI Face Detection Project

组内共享的必要代码与[期中后计划](期中后计划.md)。数据图片、真实CSV清单、模型权重、特征缓存和中间实验结果均由组内另行共享，不上传仓库。

## 当前代码

- `face_detection/common.py`：期中八条件处理、CLIP加载与缓存校验。
- `extract_features.py`：最终768维特征，支持CUDA／MPS／CPU与断点续跑。
- `models.py`：Linear、MLP（768→256→1，ReLU）。
- `tasks.py`：双来源／单来源选择、训练类别平衡与分组隔离。
- `train.py`、`evaluate.py`：共用训练、验证选模、主测试与外部测试入口。
- `metrics.py`、`summarize.py`：统一指标、逐图结果与多种子汇总。
- `tests/test_pipeline.py`：无需真实数据或CLIP权重的自动检查。

**已实现Linear与最终特征MLP；多层CLIP特征、多层MLP、RINE及其消融按计划继续实现。** 当前代码不包含LBR、旧试验报告或结果依赖。

## 安装与本地文件

Python 3.10+。安装匹配电脑平台的PyTorch／torchvision，CUDA选项见[官方安装说明](https://pytorch.org/get-started/locally/)。在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

本地文件结构：

```text
data/main/
  train.csv
  val.csv
  test.csv
  ...图片文件...
weights/
  ViT-L-14.pt      # OpenAI CLIP原始TorchScript权重，必需
  fc_weights.pth  # 公开UnivFD分类头，仅公开头参照模式需要
```

权重来源：[OpenAI CLIP](https://github.com/openai/CLIP)、[UnivFD](https://github.com/WisconsinAIVision/UniversalFakeDetect)。CLIP始终冻结，新分类模块随机初始化。

CSV沿用期中清单，至少包含：`path`（相对数据根目录）、`Target`（真人0／假图1）、`source`、`sha256`（原图片字节哈希）。可保留`source_group_id`及其他原有列。主来源沿用`imdb_wiki`、`STARGAN`、`taming_transformer_VQGAN`。图片／已知来源组保持跨划分隔离，不为接入代码重新随机切分。原分组包含人工复核，仓库不提供替代历史划分的猜测规则。

路径均可通过`--data-root`、`--weights-dir`、`--feature-root`、`--out-root`覆盖；兼容`DDA4220_DATA_ROOT`、`DDA4220_WEIGHTS_DIR`、`DDA4220_OUT_ROOT`环境变量，最后一个指特征缓存根目录。

## 提取最终特征

```bash
python -m face_detection.extract_features --device auto --out-root outputs/cache
```

`auto`按CUDA→MPS→CPU选择，也可显式指定`cuda`、`mps`或`cpu`。MPS默认batch=8，内存不足时加`--batch-size 4`。分类头在CPU训练。

沿用原图、JPEG90／80／70／60、缩半、WebP80、缩半＋JPEG70八条件；训练使用原图／JPEG80／缩半。操作后统一CLIP预处理，不对最终特征做L2归一化。Linear和MLP复用同一缓存。数据、权重或处理改变时换新缓存目录；断点续跑会核验来源哈希和分片。`--pairs train/original --limit 16`可独立试跑，输出与正式缓存隔离。

## 训练

```bash
python -m face_detection.train --head linear --task both --feature-root outputs/cache
python -m face_detection.train --head mlp --task both --feature-root outputs/cache
```

- `--task both/stargan/vqgan`：双来源，或仅相应假图来源＋真人；单来源训练和验证都排除另一假图来源。
- `--augmentation mixed3`为默认逐图逐轮随机混合，也支持`original/jpeg80/resize50`。
- 默认三个种子0／1／2、100轮、AdamW、lr=1e-3、weight_decay=1e-4、batch=256，均可用CLI配置。
- 按三条件合并验证ACC选择模型和阈值，并列优先较低FPR、较早轮次；测试不参与选模。
- 输出：`outputs/runs/<任务>/<模型>/<增强>/seed<编号>/`。默认拒绝覆盖已有运行。

只用StarGAN训练MLP的例子：

```bash
python -m face_detection.train --head mlp --task stargan --feature-root outputs/cache
```

## 评估与汇总

```bash
python -m face_detection.evaluate --checkpoint outputs/runs/both/mlp/mixed3/seed0/head.pt --feature-root outputs/cache --out-root outputs/evaluation/both_mlp_seed0
```

StarGAN→VQGAN评估：

```bash
python -m face_detection.evaluate --checkpoint outputs/runs/stargan/mlp/mixed3/seed0/head.pt --test-source vqgan --feature-root outputs/cache --out-root outputs/evaluation/stargan_to_vqgan_mlp_seed0
```

其余种子分别评估后汇总：

```bash
python -m face_detection.summarize --run-root outputs/evaluation --output outputs/metrics_summary.csv
```

自动保存ACC、AP、ROC-AUC、平衡准确率、TPR、FPR、EER、类别数量与混淆计数，以及逐图标签／分数、配置和权重。指标为0—1，多种子按样本标准差汇总，不做预测集成。AP／AUC／EER使用原始logit避免概率饱和丢失排序；逐图同时保存假图概率和logit。训练时间单独记录，不含特征提取；推理记录仅分类模块的计时。

公开头参照可用`--published-head`代替`--checkpoint`，读取本地`fc_weights.pth`并采用其默认概率阈值0.5。它与本组训练模型分别标注。

### 外部测试

DFD／RR等只需另一个数据目录中的图片和相同格式的`test.csv`，不需要训练／验证清单：

```bash
python -m face_detection.extract_features --data-root data/external --out-root outputs/external_cache --pairs test/original --device auto
python -m face_detection.evaluate --data-root data/external --feature-root outputs/external_cache --checkpoint outputs/runs/both/mlp/mixed3/seed0/head.pt --test-source all --conditions original --out-root outputs/external_evaluation/mlp_seed0
```

RR已有三个版本，应分别准备测试清单并使用`--conditions original`，通过另行保留的来源图ID配对，不把现成传播版本再压缩为本地模拟版本。DFD是人脸伪造，RR包含一般场景，结论分别解释。新训练头评估时会检查测试图／组与训练、验证的重叠以及骨干和处理身份。

## 后续开发与协作

新增多层接口时验证其最终输出与现有CLIP一致，并使用独立的多层缓存schema，记录层编号、维度和归一化／投影；现有768维缓存无法还原中间层。RINE参考[官方实现](https://github.com/mever-team/rine)，在相同输入与模块下开展消融。

本次将期中图像处理／缓存与后来普通MLP结构整理为统一入口，移除了个人路径和旧试验结果依赖。训练默认按当前计划使用验证ACC选模，不承诺逐位复现旧脚本的验证AUC选模或LBR设置。代码来源与许可说明见[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

每次提交只提交源码和文档；`.gitignore`已排除数据、清单、权重、缓存和结果。
