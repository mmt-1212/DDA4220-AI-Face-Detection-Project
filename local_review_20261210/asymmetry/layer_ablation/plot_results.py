"""Compare operational BA and ranking AUC without conflating the two."""
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(FIG/'mplconfig'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ModuleNotFoundError as error:
    if error.name != 'audit_panel_alignment':
        raise
    require_matplotlib_panel_alignment = None

font_path=Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
if font_path.is_file():
    font_manager.fontManager.addfont(str(font_path))
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial Unicode MS','Noto Sans CJK SC','Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':9,'axes.labelsize':9,
    'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False})


def main():
    assert (OUT/'evaluation_complete.json').exists()
    assert (OUT/'single19/complete.json').exists()
    rows=list(csv.DictReader((OUT/'overview.csv').open()))+list(csv.DictReader((OUT/'single19/overview.csv').open()))
    rows=[r for r in rows if r['relation']=='unseen' and r['rule']=='validation_real_fpr_1pct' and r['condition_scope']=='eight_condition_mean']
    assert len(rows)==32
    with (FIG/'plot_source.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,list(rows[0]));w.writeheader();w.writerows(rows)
    contract=dict(backend='python',question='Does fixed middle-layer pooling improve unseen-generator classification, and how much does checkpoint selection matter?',
        panels=dict(a='Operational balanced accuracy under the SAME validation-real FPR1% rule.',b='Threshold-independent ranking AUC on the SAME predictions.'),
        archetype='quantitative grid',dimensions_mm=[180,120],
        data='All 32 task/feature/normalization/checkpoint aggregates, including the separate layer19 supplement; each is a mean over 3 seeds and 8 conditions.',
        uncertainty='One sample SD over the three per-seed eight-condition means, in both panels.',
        exclusions='Known-source evaluation and secondary cutoff rules are outside this unseen-generator comparison; they remain in the CSV tables.',
        limitation='Test FPR need not equal the validation budget. AUC increases alone do not establish higher TPR or BA. Layer range is exploratory, motivated by prior pilot.')
    (FIG/'figure_contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2))
    variants=[(rep,norm) for rep in ['final_768','all_01_24','middle_12_22','single19'] for norm in ['raw','unit18']]
    labels=['最终\n原始','最终\n归一化','全层\n原始','全层\n归一化','中层\n原始','中层\n归一化','单19\n原始','单19\n归一化']
    fig,axes=plt.subplots(1,2,figsize=(180/25.4,120/25.4))
    fig.subplots_adjust(left=.09,right=.98,bottom=.25,top=.76,wspace=.28)
    colors={'stargan':'#307A9E','vqgan':'#B35E3A'}
    for panel,(metric,title) in enumerate([('balanced_accuracy','平衡准确率 BA'),('roc_auc','排序能力 AUC')]):
        ax=axes[panel];lower=[];upper=[]
        for direction,(task,name) in enumerate([('stargan','Star→VQ'),('vqgan','VQ→Star')]):
            for snapshot,style,marker in [('val_selected','-','o'),('epoch100','--','s')]:
                selected=[next(r for r in rows if r['task']==task and r['representation']==rep and r['normalization']==norm and r['snapshot']==snapshot) for rep,norm in variants]
                center=np.array([float(r[metric+'_mean'])*100 for r in selected]);sd=np.array([float(r[metric+'_sd'])*100 for r in selected])
                lower.extend(center-sd);upper.extend(center+sd)
                label=name+('：验证选轮' if snapshot=='val_selected' else '：第100轮')
                x=np.arange(8)+(direction-.5)*.045
                ax.errorbar(x,center,yerr=sd,color=colors[task],linestyle=style,marker=marker,
                    markerfacecolor=colors[task] if snapshot=='val_selected' else 'white',
                    linewidth=1.2,markersize=3.5,capsize=2,label=label)
        lo=max(0,5*np.floor((min(lower)-3)/5));hi=min(110,5*np.ceil((max(upper)+2)/5))
        ax.set(xticks=np.arange(8),xticklabels=labels,xlim=(-.4,7.4),ylim=(lo,hi),ylabel=title+'（%）')
        ax.set_yticks(np.arange(5*np.ceil(lo/5),min(100,hi)+1,10 if hi-lo>30 else 5))
        ax.grid(axis='y',color='#E5E5E5',linewidth=.6);ax.set_axisbelow(True)
        ax.text(-.12,1.1,'ab'[panel],transform=ax.transAxes,fontweight='bold',fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.99),ncol=2)
    fig.text(.09,.1,'每点为3个种子的八条件均值；误差线为种子标准差。中层=12–22层；单19为探索性补充。',fontsize=8)
    fig.text(.09,.055,'两种选轮均使用同一验证真人1%误报规则；实际测试误报率与检出率另见报告。',fontsize=8)
    fig.canvas.draw()
    base=FIG/'layer_and_epoch_comparison'
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig,json_out=str(base)+'.alignment.json',overlay_svg=str(base)+'.alignment.svg',strict=True)
    else:
        print('Optional panel-alignment checker unavailable; exporting the figure without that check.')
    fig.savefig(str(base)+'.pdf');fig.savefig(str(base)+'.svg');fig.savefig(str(base)+'.png',dpi=300)
    plt.close(fig)


if __name__=='__main__':main()
