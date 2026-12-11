"""Render actual RINE score intervals and validation-selected thresholds.

Quantitative grid. Evidence: held-out known-fake scores versus unseen-fake
scores, with real controls and unchanged checkpoint thresholds. This is a
seed-0/original-condition illustration, not a seed-averaged inference.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".matplotlib"))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

QA_TOOLS = Path(os.environ.get("FIGURE_QA_TOOLS", Path.home() / ".codex/skills/nature-figure/scripts"))
sys.path.insert(0, str(QA_TOOLS))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ModuleNotFoundError as error:
    if error.name != 'audit_panel_alignment':
        raise
    require_matplotlib_panel_alignment = None

FONT_CANDIDATES = [
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
]
for candidate in FONT_CANDIDATES:
    if candidate.exists():
        font_manager.fontManager.addfont(str(candidate))
        break
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial Unicode MS", "Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.linewidth": 0.7,
    "axes.unicode_minus": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

REAL = "#717B86"
KNOWN = "#B87937"
UNSEEN = "#3478A5"
RULES = [
    ("original", "原方法：验证ACC最大", "#32383E", "v"),
    ("validation_gap_lower_edge", "验证空档下边界", "#9873A7", "v"),
    ("validation_real_fpr_1pct", "验证1%误报规则", "#3678AD", "v"),
    ("validation_real_fpr_5pct", "验证5%误报规则", "#3B9186", "v"),
]


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def display(value, task):
    return f"{value:.5f}" if task == "stargan" else f"{value:.2f}"


def row_text(ax, y, left, right, color="#30363D"):
    transform = ax.get_yaxis_transform()
    ax.text(-0.025, y, left, transform=transform, ha="right", va="center", color=color)
    ax.text(1.025, y, right, transform=transform, ha="left", va="center", color="#30363D")


def interval(ax, row, y, color, marker, task):
    lo, hi = ax.get_xlim()
    p05, p25, median, p75, p95 = [float(row[k]) for k in ["p05", "p25", "median", "p75", "p95"]]
    assert p05 <= p25 <= median <= p75 <= p95
    # Draw the genuine quantiles; zoom clipping is explicitly marked as continuation.
    if p95 >= lo and p05 <= hi:
        ax.plot([max(lo,p05), min(hi,p95)], [y, y], color=color, lw=1.7, solid_capstyle="butt", clip_on=True)
    if p75 >= lo and p25 <= hi:
        ax.plot([max(lo,p25), min(hi,p75)], [y, y], color=color, lw=7, alpha=0.42, solid_capstyle="butt", clip_on=True)
    if lo <= median <= hi:
        ax.plot(median, y, marker=marker, markersize=6.3, color=color, linestyle="none")
    if p95 > hi:
        ax.annotate("", xy=(hi-(hi-lo)*0.005, y), xytext=(hi-(hi-lo)*0.045, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    if p05 < lo:
        ax.annotate("", xy=(lo+(hi-lo)*0.005, y), xytext=(lo+(hi-lo)*0.045, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    row_text(ax, y, row["label"], display(median, task))


def panel(ax, samples, thresholds, task, *, zoom=False):
    sample_y = [7, 6, 5, 4] if not zoom else [6, 5, 4]
    for r, y in zip(samples, sample_y):
        interval(ax, r, y, r["color"], r["marker"], task)
    selected_rules = RULES if not zoom else RULES[1:]
    for (rule, label, color, marker), y in zip(selected_rules, [2.7, 1.8, 0.9, 0] if not zoom else [2.4, 1.3, 0.2]):
        x = float(thresholds[rule]["threshold"])
        assert ax.get_xlim()[0] < x < ax.get_xlim()[1]
        ax.plot(x, y, marker=marker, markersize=7.3, color=color, linestyle="none")
        ax.plot([x, x], [3.65, max(sample_y)+0.32], color=color,
                linestyle=(0, (2, 4)), lw=0.7, alpha=0.55)
        row_text(ax, y, label, display(x, task))
    ax.axhline(3.35, color="#DDE2E7", lw=0.7)
    ax.set_ylim(-0.6, (8.0 if not zoom else 7.0))
    ax.set_yticks([])
    ax.tick_params(axis="x", length=4, color="#7B838C")
    ax.grid(axis="x", color="#E7EBEF", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("原始 logit 分数（向右越像假图）", labelpad=9)
    transform = ax.get_yaxis_transform()
    header_y = 7.75 if not zoom else 6.75
    ax.text(-0.025, header_y, "图片来源 / 阈值规则", transform=transform, ha="right", va="center", fontsize=10, color="#63707C")
    ax.text(1.025, header_y, "中位数 / 阈值", transform=transform, ha="left", va="center", fontsize=10, color="#63707C")


def render(task, rows, rules):
    known, unseen = ("StarGAN", "VQGAN") if task == "stargan" else ("VQGAN", "StarGAN")
    lookup = {(r["split"], r["target"]):r for r in rows}
    specs = [
        ("validation", "0", "验证真人", REAL, "o"),
        ("validation", "1", f"验证假图 · {known}（已知）", KNOWN, "o"),
        ("test", "0", "测试真人", REAL, "s"),
        ("test", "1", f"测试假图 · {unseen}（未见）", UNSEEN, "s"),
    ]
    samples = []
    for split, target, label, color, marker in specs:
        r = dict(lookup[split, target])
        r.update(label=f"{label}  n={r['n']}", color=color, marker=marker)
        samples.append(r)
    rules = {r["rule"]:r for r in rules}
    is_star = task == "stargan"
    fig = plt.figure(figsize=(12.8, 10.6 if is_star else 6.8))
    fig.text(0.04, 0.963, f"{known} 训练 → {unseen} 未见生成器测试", fontsize=18, color="#202830", va="top")
    epoch = rows[0]["checkpoint_epoch"]
    fig.text(0.04, 0.925, f"RINE · seed 0 · 第{epoch}轮权重 · 图片分数展示原图条件", fontsize=11, color="#63707C", va="top")
    handles = [
        Line2D([], [], color=REAL, marker="o", linestyle="none", label="圆点/方点：中位数"),
        Line2D([], [], color=REAL, lw=1.7, label="细线：中间90%范围"),
        Line2D([], [], color=REAL, lw=7, alpha=0.42, label="粗线：中间50%范围"),
        Line2D([], [], color="#32383E", marker="v", linestyle="none", label="倒三角：判定阈值"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.032, 0.892), ncol=4,
               frameon=False, handlelength=1.6, columnspacing=1.5)
    if is_star:
        ax = fig.add_axes([0.265, 0.53, 0.585, 0.295], label="a")
        ax.set_xlim(-0.45, 7.5)
        ax.set_xticks([0, 2, 4, 6])
        panel(ax, samples, rules, task)
        ax.text(0, 1.065, "a  全范围", transform=ax.transAxes, fontsize=12, va="bottom")
        zoom = fig.add_axes([0.265, 0.125, 0.585, 0.295], label="b")
        zoom.set_xlim(-0.0665, -0.0535)
        zoom.set_xticks([-0.066, -0.063, -0.060, -0.057, -0.054])
        panel(zoom, [samples[0], samples[2], samples[3]], rules, task, zoom=True)
        zoom.text(0, 1.065, "b  局部放大：真人与未见假图附近", transform=zoom.transAxes, fontsize=12, va="bottom")
        fig.text(0.04, 0.055, "局部图中，未见假图的分数范围向右延伸；已知假图与原阈值位于局部范围以外。", fontsize=10, color="#63707C")
    else:
        ax = fig.add_axes([0.265, 0.205, 0.585, 0.605], label="a")
        ax.set_xlim(-65, 165)
        ax.set_xticks([-50, 0, 50, 100, 150])
        panel(ax, samples, rules, task)
    fig.text(0.04, 0.030 if is_star else 0.075,
             "阈值由验证集的原图、JPEG80、缩半共同确定；图中的1%/5%指验证误报目标。", fontsize=10, color="#63707C")
    fig.text(0.04, 0.010 if is_star else 0.040,
             "同一数轴上，图片分数 ≥ 某个阈值即判为假图。融合分数使用另一尺度，未画入本图。", fontsize=10, color="#63707C")
    stem = HERE / f"rine_{task}_score_axis"
    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig, json_out=stem.with_suffix(".alignment.json"),
            overlay_svg=stem.with_suffix(".alignment.svg"), column_groups=[["a", "b"]] if is_star else None, strict=True)
    else:
        print('Optional panel-alignment checker unavailable; exporting the figure without that check.')
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    return stem


def main():
    sources = [HERE.parent/"rine_actual_score_comparison.csv", HERE.parent/"validation_thresholds.csv"]
    raw_samples, raw_rules = map(read_csv, sources)
    contract = dict(
        conclusion="Unseen-generator fake logits can fall below source-validation thresholds while real logits remain similar.",
        archetype="quantitative grid", backend="python", export="explanatory figures; PNG300dpi, editable PDF/SVG",
        selection="RINE seed0 original-condition distributions, both cross-generator directions, same as preceding numerical example",
        counts=dict(source_distribution_rows=len(raw_samples),selected_distribution_rows=8),
        spread="P05-P95 and P25-P75 across distinct images; not confidence intervals or seed error bars",
        excluded="Other seeds are in the source CSV; current figures deliberately illustrate the preceding seed0 example.",
        threshold_scope="One cutoff selected jointly from validation original/jpeg80/resize50, then transferred unchanged",
        no_raw_images=True, no_hypothesis_test=True,
        sources=[dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],
    )
    (HERE/"figure_contract.json").write_text(json.dumps(contract,indent=2))
    chosen=[];chosen_rules=[]
    for task in ["stargan", "vqgan"]:
        rows=[r for r in raw_samples if r["task"]==task and r["seed"]=="0" and r["condition"]=="original"]
        rules=[r for r in raw_rules if r["task"]==task and r["seed"]=="0" and r["head"]=="rine"]
        assert len(rows)==4 and len(rules)==4
        assert {r["head"] for r in rows}=={"rine"}
        assert all(float(r["threshold"])==float(next(t for t in rules if t["rule"]=="original")["threshold"]) for r in rows)
        print(render(task, rows, rules))
        chosen.extend(rows);chosen_rules.extend(rules)
    for name,rows in [("plot_source_distributions.csv",chosen),("plot_source_thresholds.csv",chosen_rules)]:
        with (HERE/name).open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__ == "__main__":
    main()
