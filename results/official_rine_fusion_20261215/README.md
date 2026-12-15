# 官方 RINE 直测与 StyleGAN3 融合补充实验

基于主分支 536e139。内部测试沿用原来的 2,000 张真人，分别配 1,000 张 StarGAN 和 1,000 张 VQGAN。外部补充测试使用同一批真人和 500 张 StyleGAN3。以下指标均为百分数，每个种子内八条件等权，再对种子取平均。官方预训练模型只推理一次。逐条件均值和种子标准差见 [summary.csv](summary.csv)，mean8 表示八条件均值。

## StyleGAN3 补充集

采用 [Zenodo 18177207](https://zenodo.org/records/18177207) 的 256×256 ZIP，将 256/0.png 到 256/1999.png 的完整路径按字符串升序排列，推理前固定前 500 张。逐项验证 ZIP CRC、SHA256 唯一性和与项目三份清单的哈希交集为空。与组员锁定 500 张的重合度未知，两组结果应分开报告。补充集使用主真人池。原盲测清单、129 张独立真人及 Palette、SD1.5 图片仍需由数据持有人提供，才能复核对应外测。

| 训练 | 检测器 | TPR | FPR | ACC | BA | AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|
| stargan | final_raw | 30.14 | 1.75 | 84.63 | 64.19 | 92.25 | 72.09 |
| stargan | layer19 | 96.77 | 1.73 | 97.97 | 97.52 | 99.80 | 99.20 |
| stargan | fusion | 91.02 | 2.00 | 96.60 | 94.51 | 99.37 | 97.31 |
| vqgan | final_raw | 99.62 | 1.62 | 98.63 | 99.00 | 99.97 | 99.89 |
| vqgan | layer19 | 100.00 | 2.92 | 97.67 | 98.54 | 100.00 | 99.99 |
| vqgan | fusion | 100.00 | 2.97 | 97.62 | 98.51 | 100.00 | 100.00 |
| ProGAN4 | rine_official | 27.70 | 0.09 | 85.47 | 63.80 | 95.84 | 84.26 |
| ProGAN4 | rine_project | 36.55 | 0.24 | 87.12 | 68.16 | 95.64 | 84.97 |

StarGAN 训练时，Fusion 比第 19 层单路平均少检出 5.75 个百分点。VQGAN 训练时两者均达到 100%。官方 RINE 在此子集的原图检出率为 99.60%，JPEG80 下为 1.60%。各处理条件的误报和排序指标见 [逐次记录](style_metrics.csv)。

## StarGAN 测试

| 训练 | 检测器 | TPR | FPR | ACC | BA | AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|
| ProGAN4 | rine_official | 83.71 | 0.09 | 94.51 | 91.81 | 99.35 | 98.96 |
| ProGAN4 | rine_project | 94.23 | 0.24 | 97.92 | 96.99 | 99.86 | 99.78 |
| vqgan | final_raw | 57.80 | 1.62 | 84.85 | 78.09 | 97.45 | 94.78 |
| vqgan | layer19 | 96.18 | 2.92 | 96.78 | 96.63 | 99.66 | 99.29 |
| vqgan | fusion | 95.94 | 2.97 | 96.67 | 96.49 | 99.59 | 99.18 |

## VQGAN 测试

| 训练 | 检测器 | TPR | FPR | ACC | BA | AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|
| ProGAN4 | rine_official | 26.61 | 0.09 | 75.48 | 63.26 | 96.77 | 93.80 |
| ProGAN4 | rine_project | 8.25 | 0.24 | 69.26 | 54.01 | 87.30 | 78.32 |
| stargan | final_raw | 31.28 | 1.75 | 75.93 | 64.77 | 90.24 | 81.58 |
| stargan | layer19 | 65.48 | 1.73 | 87.34 | 81.88 | 98.58 | 96.64 |
| stargan | fusion | 61.89 | 2.00 | 85.96 | 79.94 | 97.42 | 94.36 |

## 复核与解释

- [rine_official](rine_official.csv) 直接加载 [作者发布的 ProGAN 4-class 权重](https://github.com/mever-team/rine/blob/main/ckpt/model_4class_trainable.pth)，两层投影、宽度 1024，冻结 ViT-L/14。先做项目指定的图像处理，再按作者的常规 GAN 评估流程中心裁剪 224（小图补零）、CLIP 归一化，sigmoid 概率严格大于 0.5 判假。未在项目数据上训练或调阈值。对原图、JPEG60、缩半各取测试清单前 12 张，用 OpenAI eager 视觉编码器和作者的原模型逐个复核，36 个 logit 最大绝对差为 0。
- [rine_project](rine_project.csv) 使用同一权重和阈值，复用项目缩放后中心裁剪的 FP16 缓存。与上一行同时存在预处理和缓存精度差异。RINE 的 AUC、AP 按作者推理的 FP32 概率排序，阈值列用对应的 logit 0。两种 RINE 都与项目内重训版分开。
- [双路复算](fusion_replay.csv) 复用第 100 轮最终特征 MLP 与组员 E6 第 19 层权重，每方向三个种子。最终特征为历史 MPS 缓存，第 19 层为 CPU 缓存，按 18 倍单位向量输入。每路用三种验证真人视图合并计算中位数和四分位距，标准化后等权平均。三种视图各自最多允许 10/1000 个误报，取三者中最高的门槛。测试 FPR 为实测值。48 行 Fusion 的 TPR 和 FPR 与仓库完全一致，最大 AUC 绝对差约 0.000003。单独第 19 层最多相差一张假图或一张真人。delta 列为本次减仓库记录。
- 官方固定阈值与 Fusion 的验证预算不同。roc_tpr_fpr1 使用测试标签作诊断，不能用于选择阈值。压缩视图共享原图，种子共享测试样本。

## 复算

将本目录作为 work/dec15，使用仓库 local_review_20261210/source 作为 PYTHONPATH。依赖 PyTorch、torchvision、Pillow、NumPy、scikit-learn。按项目约定，图片、特征、逐图清单和权重在本地提供。

1. work/formal_data 下放原三份 CSV 和图片，work/weights 放 ViT-L-14.pt。作者权重放在本目录，文件名 model_4class_trainable.pth，SHA256 为 6535ff6ecfa88d33c081e561c2cb2dcb594a1006b050eddb72a72ce005ed2ca1。
2. work/historical_features_20261210/features 和 work/formal_cache/features_multilayer 放对应缓存。work/dec10_fixed_baseline_mps 下按任务放 12 月 10 日最终 MLP 固定轮次包（任务/mlp/mixed3/seed编号/checkpoints/epoch-100.pt）。本目录 e6 下解压 01_E6_weights_validation.zip。将仓库 local_review_20261210/asymmetry/layer_ablation/external_faces/fusion_metrics.csv 复制成本目录 reference.csv。
3. 下载完整 StyleGAN3_256x256_images.zip 为本目录 style256.zip。使用全新输出目录或已核实的同版本缓存。在本目录依次执行以下命令。

```bash
python -c "from pathlib import Path; Path('style_selection.txt').write_text(chr(10).join(sorted(f'256/{i}.png' for i in range(2000))[:500])+chr(10))"
python direct.py ../formal_data ../weights model_4class_trainable.pth direct
python evaluate.py
python external.py
python summary.py
```

本次通过 HTTP Range 读取所需图片和 ZIP 中央目录，校验所选文件。完整下载复算时脚本另核对 Zenodo 发布的整包 MD5。
