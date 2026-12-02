"""Build numeric tables from audited outputs, with this experiment's interpretation.

The prose is specific to the six-group protocol and the existing main dataset.
Review the interpretation again if changing datasets or training settings.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_detection import common

CONDITIONS = ["original", "jpeg90", "jpeg80", "jpeg70", "jpeg60", "resize50", "webp80", "resize50_jpeg70"]
LABEL = dict(original="原图", jpeg90="JPEG90", jpeg80="JPEG80", jpeg70="JPEG70", jpeg60="JPEG60",
             resize50="宽高缩半", webp80="WebP80", resize50_jpeg70="缩半＋JPEG70")
TASK = {"both": "双来源", "stargan": "StarGAN→VQGAN", "vqgan": "VQGAN→StarGAN"}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"]*len(headers)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, destination = args.run_root.resolve(), args.output.resolve()
    audit = json.loads((root / "audit.json").read_text())
    assert audit["passed"] and audit["protocol_sha256"] == common.file_digest(root / "protocol.json")
    for path, digest in audit["artifact_sha256"].items():
        assert common.file_digest(root / path) == digest, f"Outputs changed after audit: {path}"
    protocol = json.loads((root / "protocol.json").read_text())
    status = json.loads((root / "status.json").read_text())
    with (root / "metrics_summary.csv").open() as file:
        summary = list(csv.DictReader(file))
    index = {(r["task"], r["model"], r["condition"]): r for r in summary}
    groups = protocol["groups"]

    def cell(task, head, condition, metric="acc", digits=2):
        r = index[(task, head, condition)]
        return f"{100*float(r[metric+'_mean']):.{digits}f} ± {100*float(r[metric+'_std']):.{digits}f}"

    def both_acc(head, condition):
        return 100 * float(index[("both", head, condition)]["acc_mean"])

    def average(task, head):
        values = []
        for seed in protocol["seeds"]:
            path = root / "runs" / task / head / "mixed3" / f"seed{seed}" / "evaluation/metrics_per_seed.csv"
            with path.open() as file:
                values.append(np.mean([float(r["acc"]) for r in csv.DictReader(file)]))
        return np.asarray(values)

    def mean_sd(values, scale=100, digits=3):
        return f"{scale*np.mean(values):.{digits}f} ± {scale*np.std(values, ddof=1):.{digits}f}"

    acc_rows = [[LABEL[c]] + [cell(g["task"], g["head"], c) for g in groups] for c in CONDITIONS]
    acc_rows.append(["八条件平均"] + [mean_sd(average(g["task"], g["head"]), digits=2) for g in groups])
    ap_rows = [[LABEL[c]] + [cell(g["task"], g["head"], c, "ap") for g in groups] for c in CONDITIONS]
    headers = ["测试处理", "1 双来源Linear", "2 双来源MLP", "5 Star→VQ Linear",
               "6 Star→VQ MLP", "9 VQ→Star Linear", "10 VQ→Star MLP"]
    delta_rows = []
    for task in TASK:
        delta = average(task, "mlp")-average(task, "linear")
        delta_rows.append([TASK[task], mean_sd(average(task, "linear")), mean_sd(average(task, "mlp")),
                           mean_sd(delta), ", ".join(f"{100*d:+.3f}" for d in delta)])
    diagnostic_rows = []
    for group in groups:
        t, h = group["task"], group["head"]
        diagnostic_rows.append([f"第{group['group']}组 {TASK[t]} {h.upper() if h == 'mlp' else 'Linear'}"] +
                               [cell(t, h, "original", m) for m in ("acc", "balanced_accuracy", "tpr", "fpr", "roc_auc")])
    cost_rows = []
    for group in groups:
        fits = sorted([r for r in audit["checkpoints"] if r["group"] == group["group"]], key=lambda r: r["seed"])
        cost_rows.append([group["group"], TASK[group["task"]], group["head"],
                          f"{fits[0]['head_parameters']:,}",
                          "/".join(str(r["best_epoch"]) for r in fits),
                          mean_sd([r["validation_acc"] for r in fits]),
                          mean_sd([r["train_seconds"] for r in fits], scale=1, digits=2)])
    text = f"""# 冻结CLIP轻量分类头对模拟社交媒体处理的鲁棒性对照实验

**DDA4220｜2026年12月2日｜组内共享版**

## 摘要

本实验围绕模拟社交媒体处理后的人脸真伪检测，对比冻结CLIP ViT-L/14上的Linear与MLP。双来源训练作为主对照，检查含原图在内的八条件表现；两个单来源方向补充检查跨生成器适用范围。沿用12,000张人脸图，共6组配置、18次训练。

主对照的八条件平均ACC为Linear {mean_sd(average('both','linear'))}%、MLP {mean_sd(average('both','mlp'))}%；最差条件均为WebP80，分别为{both_acc('linear','webp80'):.2f}%和{both_acc('mlp','webp80'):.2f}%。普通MLP收益较小且未覆盖所有处理条件。后续多层模型应优先检验能否减少处理退化；跨来源漏检作为补充结果说明适用范围。

## 1. 实验问题与范围

**主问题：在相同混合增强训练下，改变轻量分类头能否减少压缩、缩放带来的检测性能下降，同时保留原图表现？** 两个单来源方向作为补充，观察处理影响是否随生成来源变化；未见来源在原图上的低分不等同于处理造成的退化。

本报告覆盖第1／2／5／6／9／10组：第1／2组是双来源主对照，其余为来源留出补充评估。多层MLP、RINE、DFD与RR尚未完成。本次Linear为重新训练分类头的UnivFD式基线，不是公开分类头直接评估，也不称为原论文完整复现。

## 2. 数据与实验设计

### 2.1 数据划分与每组用途

数据沿用期中12,000张：IMDB-WIKI真人6,000张、StarGAN假图3,000张、VQGAN假图3,000张。完整清单的训练／验证／测试分别为6,000／2,000／4,000张。

| 组别 | 模型 | 训练集：真人／StarGAN／VQGAN | 验证集：真人／StarGAN／VQGAN | 测试集：真人／StarGAN／VQGAN | 目的 |
| --- | --- | --- | --- | --- | --- |
| 1 | Linear | 3000／1500／1500 | 1000／500／500 | 2000／1000／1000 | 双来源基线 |
| 2 | MLP | 3000／1500／1500 | 1000／500／500 | 2000／1000／1000 | 同数据下增加分类能力 |
| 5 | Linear | 1500／1500／0 | 1000／500／0 | 2000／0／1000 | StarGAN→VQGAN |
| 6 | MLP | 1500／1500／0 | 1000／500／0 | 2000／0／1000 | 同方向模型对照 |
| 9 | Linear | 1500／0／1500 | 1000／0／500 | 2000／1000／0 | VQGAN→StarGAN |
| 10 | MLP | 1500／0／1500 | 1000／0／500 | 2000／1000／0 | 同方向模型对照 |

单来源训练从原有3,000张训练真人中固定抽取1,500张，与1,500张假图平衡；抽样种子为20261201。两个单来源任务使用同一批真人子集，同一任务的Linear、MLP及三个训练种子也共用清单。验证与测试保留对应来源的全部图片，不额外平衡。

单来源实验的留出假图来源不进入训练或验证。双来源测试真假各2,000张；单来源测试真人2,000张、假图1,000张，因此即使全部判为真人，ACC也有66.67%。报告同时检查平衡准确率和假图检出率，避免误读约70%的ACC。

### 2.2 图像处理

训练时，每张图片在每个epoch从**原图、JPEG质量80、宽高各缩为一半**中等概率选择一种。同一个种子下，Linear与MLP的样本顺序和增强选择一致。验证使用三条件合并结果，同一原图的三个版本属于同一划分。

测试分别使用：原图、JPEG90、JPEG80、JPEG70、JPEG60、宽高缩半、WebP80、缩半后JPEG70。先执行编码／缩放，再执行标准CLIP预处理：短边缩放到224、中心裁剪224×224、转换RGB及标准归一化。缩放使用双三次插值。

这些操作模拟部分传播退化。本实验没有实际上传和下载社交平台，不能把结果解释为已经验证真实平台转发鲁棒性。

### 2.3 分组与缓存核验

逐张重算原图SHA-256，12,000张字节哈希均与清单一致，且跨训练、验证、测试无精确重复；清单提供的来源组也无跨划分重叠。IMDB-WIKI依据已有身份编号分组；StarGAN依据编号规律、图像相似性与人工复核推断来源组，仍可能遗漏未识别的同源图片。VQGAN保留历史划分，不能据此声称已获得完整身份级隔离。

CLIP保持冻结，因此复用已提取的最终768维特征。使用前校验原图清单、CLIP权重、预处理实现、依赖版本与每个特征分片的校验和，确认与当前配置一致。原有特征在MPS提取、以float16保存；本次读取后转float32，在CPU训练分类头。两种模型共用同一缓存，不对最终特征做L2归一化。

## 3. 模型、训练与评估

| 项目 | Linear | MLP |
| --- | --- | --- |
| 输入 | 冻结CLIP的最终768维特征 | 完全相同 |
| 结构 | 768→1 | 768→256→ReLU→1 |
| 可训练参数 | 769 | 197,121 |
| 训练损失 | BCEWithLogitsLoss | 完全相同 |
| 优化器 | AdamW，lr=0.001，weight decay=0.0001 | 完全相同 |
| 训练预算 | 100 epochs，batch size=256 | 完全相同 |
| 随机种子 | 0、1、2 | 完全相同 |

每次训练均从同一CLIP预训练权重和独立随机初始化的分类头开始；不从期中A／B／C／D分类头继续训练。MLP未增加dropout、对比损失、LBR、多层CLIP特征或其他模块，两个版本的差异集中在分类头结构。

**模型及决策阈值通过对应验证集选择，再报告测试结果。** 三条件合并验证ACC最高的epoch被保留；并列时优先真人误报率更低的模型，再选更早的epoch。每个模型在所有测试条件共用其验证得到的决策规则。本次所有18次训练完成后才统一运行测试，未依据测试结果调整参数；也未对Linear和MLP分别开展学习率搜索，因此结果代表统一设置下的对照，并非各自调参后的最佳上限。

真人记为0，假图记为1。主指标为ACC与AP，辅助指标为ROC-AUC、平衡准确率、假图检出率TPR、真人误报率FPR及EER。平衡准确率为“真人判对比例与假图判对比例的平均”；AP、AUC和EER使用原始logit，保留分数排序。

所有“均值±标准差”来自三个种子，标准差使用样本标准差，不是置信区间，也不是三份独立数据集。表内百分数可能因四舍五入显示100.00，不代表每个原始指标都恰好为1。

## 4. 实验结果

### 4.1 ACC：处理鲁棒性主对照与补充结果

单位为%，均为训练及验证完成后的测试ACC。**双来源第1／2组为主对照，其余列为来源留出补充结果，分别解读。**

主对照中，Linear与MLP的原图ACC为{both_acc('linear','original'):.2f}%和{both_acc('mlp','original'):.2f}%；WebP80相对原图下降{both_acc('linear','original')-both_acc('linear','webp80'):.2f}和{both_acc('mlp','original')-both_acc('mlp','webp80'):.2f}个百分点，缩半＋JPEG70下降{both_acc('linear','original')-both_acc('linear','resize50_jpeg70'):.2f}和{both_acc('mlp','original')-both_acc('mlp','resize50_jpeg70'):.2f}个百分点。这些同一模型的原图—处理版差异直接对应项目主问题。

{table(headers, acc_rows)}

“八条件平均”先在每个种子内对八个ACC取等权平均，再跨种子汇总。它是处理条件的描述性平均；同一批图片反复处理，不能把八条件当成八份独立测试集。

### 4.2 AP：辅助检查分数排序

单位为%，同样为三个种子的均值±样本标准差。不同任务的真假比例与假图来源不同，AP优先用于同一任务内的模型比较。

{table(headers, ap_rows)}

### 4.3 MLP相对Linear的改变量

下表使用八条件平均ACC；差值按相同种子配对计算。差值单位为百分点，正数表示MLP更高。

{table(['任务', 'Linear平均ACC（%）', 'MLP平均ACC（%）', 'MLP−Linear（百分点）', '种子0／1／2的差值'], delta_rows)}

双来源的平均提升只有约0.06个百分点，且并非所有处理都提高。例如JPEG60从98.94%变为98.78%；WebP80从96.64%变为96.91%，但MLP在该条件的种子波动更大。不能将这一小幅平均差异写成明确的全面优势。

StarGAN→VQGAN的平均变化约−0.16个百分点，三个种子的改变量方向不一致。VQGAN→StarGAN约−1.58个百分点，三个种子均下降。就本次测试ACC而言，没有证据表明扩大最终分类头改善了跨来源泛化。

### 4.4 补充实验：跨生成器适用范围

以下为原图条件，单位为%。该结果说明来源变化下的局限；原图上的漏检不能归因于本次额外处理。AUC作辅助，实际检出效果看ACC、平衡准确率、TPR和FPR。

{table(['组别', 'ACC', '平衡准确率', '假图TPR', '真人FPR', 'ROC-AUC'], diagnostic_rows)}

StarGAN→VQGAN时，原图假图检出率只有约17%—18%；VQGAN→StarGAN约17%—20%。真人占测试集的三分之二，且误报率很低，因此总ACC仍可达到72%—73%。这说明模型漏掉了大量来自未见来源的假图，不能仅凭总ACC认为跨来源检测可靠。

有些条件的AP／AUC仍然很高，说明分数包含一定区分信息；这并不能替代当前训练、验证流程下的实际测试ACC和检出率。尤其StarGAN→VQGAN的AP从原图约92%降至缩半＋JPEG70约61%—65%，表明跨来源与图像处理叠加时，排序本身也会退化。

## 5. 结论与解释

**主对照：普通MLP对处理鲁棒性的改善有限。** 双来源模型整体较强，WebP80与缩半＋JPEG70仍有相对原图的下降。MLP略微提高八条件平均和最差条件ACC，但JPEG60等条件未改善；参数量约增至256倍，不能据小幅平均收益宣称全面优势。

**后续主线：检验中间层信息与融合是否提供额外帮助。** 沿用统一协议，重点比较处理后表现、相对原图降幅和计算成本；通过消融区分结构与损失贡献，不预先承诺RINE有效。

**补充结果：跨来源仍存在明显漏检。** 两个单来源方向没有稳定的MLP ACC收益，说明适用范围有限；这不能取代处理鲁棒性主结论。双来源与单来源的训练量和测试组成不同，整体差距不能全部归因于来源变化。处理效果也并非单调：部分跨来源条件ACC提高而AP下降，应分开解释。

## 6. 计算成本与可复核性

运行环境为{protocol['runtime']['platform']}，Python {protocol['runtime']['python'].split()[0]}、PyTorch {protocol['runtime']['torch']}；分类头使用CPU、{protocol['runtime']['threads']}线程。下面每项时间均为完成100个epoch的分类头训练墙钟时间，包含每轮验证及保存，不包含进程启动、缓存加载及此前CLIP特征提取时间。选中epoch按种子0／1／2排列。

{table(['组别', '任务', '分类头', '可训练参数', '选中epoch（0／1／2）', '验证ACC（%）', '每次训练秒数'], cost_rows)}

本次批处理从各配置训练到评估、汇总共耗时约{status['elapsed_seconds']:.1f}秒；它复用了冻结CLIP特征，不能作为从原始图片提取特征、训练及推理的端到端耗时。分类头推理时间另存各模型的evaluation.json，未将其当作完整CLIP检测速度。

代码自动检查16项通过。另行使用sklearn与NumPy核验，覆盖18份权重、144行逐种子／逐条件指标、480,000条逐图预测与48行汇总结果；保存权重的验证ACC可重放，保存预测的混淆计数、ACC、AP、AUC、平衡准确率、TPR、FPR、EER及种子汇总均一致。NumPy抽样重算logit的最大绝对偏差为{audit['sampled_numpy_logit_max_absolute_difference']:.2e}。

## 7. 局限与后续研究位置

本实验的价值是形成可复核的结构对照和明确失败条件，不声称提出新方法。测试清单在此前项目探索中已被查看过，因此本次属于历史划分上的统一重新评估；虽然本批没有按测试结果调参，也不能称为全新的盲测。

后续多层MLP与RINE复用原定划分、增强、种子和训练预算，首先比较双来源下八条件平均、最差条件和相对原图降幅，再通过消融解释差异。来源留出补充评估保持不变；RR用于检查真实传播适用性，DFD用于额外任务迁移检查。当前结果来自本地模拟处理，不能直接视为真实平台验证。

## 8. 文件与复现入口

- [一键训练和测试脚本](../scripts/run_six_groups.py)：保存配置后，先完成18次训练，再统一测试与汇总。
- [独立核验脚本](../scripts/audit_six_groups.py)：重算原图哈希、检查划分与权重、复算指标和种子汇总。
- [报告生成脚本](../scripts/write_six_report.py)：从已核验结果生成本报告。
- [训练协议](../results/basic_linear_mlp/final_six_20261202/protocol.json)：包含数据、特征、权重和代码哈希、环境与样本数量。
- [完整七项指标汇总CSV](../results/basic_linear_mlp/final_six_20261202/metrics_summary.csv)：48行，包含八条件的所有指标均值与标准差。
- [核验记录](../results/basic_linear_mlp/final_six_20261202/audit.json)：18份模型记录、配对ACC差值及检查结果。
- 权重与逐图输出：`results/basic_linear_mlp/final_six_20261202/runs/<both|stargan|vqgan>/<linear|mlp>/mixed3/seed<0|1|2>/`；每次保存head.pt、config.json、history.csv、costs.json及evaluation子目录。

本轮分类头权重、配置、训练日志、指标、逐图预测和核验记录与代码、报告一并随GitHub共享；原始图片、数据集清单、CLIP预训练权重和特征缓存不入库。

在仓库根目录，使用组内共享的正式数据、权重及可信特征缓存运行（输出目录应为空）：

```bash
python3 scripts/run_six_groups.py --data-root data/main --feature-root cache --weights-dir weights --out-root results/basic_linear_mlp/final_six_new
python3 scripts/audit_six_groups.py --run-root results/basic_linear_mlp/final_six_new --data-root data/main --feature-root cache --weights-dir weights
python3 scripts/write_six_report.py --run-root results/basic_linear_mlp/final_six_new --output reports/六组训练实验报告.md
```

输入准备及单个训练入口见[README](../README.md)。报告脚本的解释文字针对本次主数据与统一设置；改变数据或设置时需重新核对解释。

## 附：可用于英文报告的结果段落

Our primary question is whether a lightweight classifier on frozen CLIP features can improve AI-face detection robustness to simulated social-media image processing while maintaining performance on original images. Under a shared mixed-augmentation protocol, the dual-source Linear and MLP models achieved mean accuracy of {100*average('both','linear').mean():.2f}% and {100*average('both','mlp').mean():.2f}% across eight conditions, including original images. Their lowest mean accuracy occurred under WebP80: {both_acc('linear','webp80'):.2f}% and {both_acc('mlp','webp80'):.2f}%, respectively, corresponding to drops of {both_acc('linear','original')-both_acc('linear','webp80'):.2f} and {both_acc('mlp','original')-both_acc('mlp','webp80'):.2f} percentage points from their original-image accuracy. The larger MLP provided only small gains and did not improve every condition. Source-held-out experiments were retained as supplementary tests and showed substantial missed detections. Further evaluation will prioritize processing robustness with intermediate-layer features and fusion methods, while using held-out sources and external data to assess the limits of applicability.
"""
    result_href = Path(os.path.relpath(root, destination.parent)).as_posix()
    repo_href = Path(os.path.relpath(ROOT, destination.parent)).as_posix()
    text = text.replace("../results/basic_linear_mlp/final_six_20261202", result_href)
    text = text.replace("../scripts/", repo_href + "/scripts/")
    text = text.replace("../README.md", repo_href + "/README.md")
    text = text.replace("results/basic_linear_mlp/final_six_20261202/runs/", str(root.relative_to(ROOT)) + "/runs/"
                        if root.is_relative_to(ROOT) else str(root) + "/runs/")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf8")
    print(f"Wrote {destination} ({len(text)} characters)")


if __name__ == "__main__":
    main()
