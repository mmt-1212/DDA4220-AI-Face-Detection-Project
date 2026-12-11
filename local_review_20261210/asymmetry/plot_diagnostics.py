"""Python figures from the complete diagnostic tables; no simulated observations."""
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
from matplotlib.lines import Line2D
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
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial Unicode MS','Noto Sans CJK SC','Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':9,'axes.titlesize':10,
    'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False})
COLORS=['#307A9E','#B35E3A']
DIRECTIONS=[('stargan','vqgan','StarGAN → VQGAN'),('vqgan','stargan','VQGAN → StarGAN')]


def read(name):
    return list(csv.DictReader((OUT/name).open()))


def write(name,rows):
    with (FIG/name).open('w',newline='') as file:
        w=csv.DictWriter(file,list(rows[0]));w.writeheader();w.writerows(rows)


def save(fig,name):
    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig,json_out=str(FIG/(name+'.alignment.json')),
            overlay_svg=str(FIG/(name+'.alignment.svg')),strict=True)
    else:
        print('Optional panel-alignment checker unavailable; exporting the figure without that check.')
    fig.savefig(FIG/(name+'.pdf'))
    fig.savefig(FIG/(name+'.svg'))
    fig.savefig(FIG/(name+'.png'),dpi=300)
    plt.close(fig)


def main():
    contract=dict(backend='python',export='Report figures, 180 mm wide; editable PDF/SVG and PNG preview.',
        figure1_claim='The weaker transfer direction loses more ranking performance under several image degradations.',
        figure1_evidence='Same full-data archived MLPs; per-condition mean and sample SD over three matched seeds.',
        figure2_claim='Intermediate features contain transferable signals that the final representation captures less effectively in this pilot.',
        figure2_panels=dict(a='Localize the layer dependence on original images.',b='Check the layer19-versus-final contrast after matched processing interventions.'),
        figure2_statistics='One group-reduced 720-image sample, 96 real + 96 held-out fake test images per direction. Lines/points alpha=1; ranges are sensitivity over alpha .1,1,10, not confidence intervals.',
        limitations='Layer19 is an exploratory representative selected after inspecting the layer scan. AUC does not imply a usable threshold or high ACC. No test-based layer recommendation is a confirmed main result.')
    (FIG/'figure_contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2))
    rows=read('archived_head_metrics.csv')
    conditions=['original','jpeg90','jpeg80','jpeg70','jpeg60','resize50','webp80','resize50_jpeg70']
    labels=['原图','JPEG90','JPEG80','JPEG70','JPEG60','缩小50%','WebP80','缩小50%\n+ JPEG70']
    fig,ax=plt.subplots(figsize=(180/25.4,105/25.4))
    fig.subplots_adjust(left=.105,right=.98,bottom=.21,top=.84)
    source=[]
    for j,(task,target,label) in enumerate(DIRECTIONS):
        means=[];sd=[]
        for condition in conditions:
            values=[float(r['roc_auc'])*100 for r in rows if r['task']==task and r['head']=='mlp' and r['test_fake']==target and r['condition']==condition and r['rule']=='original']
            assert len(values)==3
            means.append(np.mean(values));sd.append(np.std(values,ddof=1))
            source.append(dict(task=task,test_fake=target,condition=condition,auc_mean_percent=float(means[-1]),auc_seed_sd=float(sd[-1])))
        ax.errorbar(np.arange(8)+(j-.5)*.07,means,yerr=sd,fmt='o-',color=COLORS[j],
            linewidth=1.5,markersize=4,capsize=2,label=label)
    ax.set(xticks=np.arange(8),xticklabels=labels,ylim=(77,102),yticks=[80,85,90,95,100],ylabel='跨生成器 AUC（%）')
    ax.grid(axis='y',color='#E5E5E5',linewidth=.6)
    ax.set_axisbelow(True)
    fig.legend(loc='upper center',bbox_to_anchor=(.54,.985),ncol=2)
    fig.text(.105,.045,'同一批已训练 MLP；每点为3个种子的均值，误差线为种子标准差。',fontsize=8)
    write('processing_curve_source.csv',source)
    save(fig,'processing_asymmetry')

    probes=read('layer_probe_metrics.csv')
    def auc(task,target,condition,rep,alpha):
        match=[r for r in probes if r['task']==task and r['test_fake']==target and r['train_condition']==condition and r['test_condition']==condition and r['representation']==rep and float(r['alpha'])==alpha]
        assert len(match)==1
        return float(match[0]['roc_auc'])*100
    fig,axes=plt.subplots(1,2,figsize=(180/25.4,110/25.4),gridspec_kw={'width_ratios':[1.45,1]})
    fig.subplots_adjust(left=.09,right=.98,bottom=.29,top=.82,wspace=.28)
    source=[]
    for j,(task,target,label) in enumerate(DIRECTIONS):
        values=np.array([[auc(task,target,'original',f'layer_{i:02d}',alpha) for i in range(1,25)] for alpha in [.1,1.,10.]])
        axes[0].plot(np.arange(1,25),values[1],color=COLORS[j],linewidth=1.4)
        axes[0].fill_between(np.arange(1,25),values.min(0),values.max(0),color=COLORS[j],alpha=.13,linewidth=0)
        final=[auc(task,target,'original','final_768',alpha) for alpha in [.1,1.,10.]]
        axes[0].errorbar([26+(j-.5)*.35],[final[1]],yerr=[[final[1]-min(final)],[max(final)-final[1]]],fmt='s',color=COLORS[j],markersize=4,capsize=2)
        for i in range(24):
            source.append(dict(panel='a',task=task,representation=f'layer_{i+1:02d}',condition='original',central_auc=values[1,i],sensitivity_low=values[:,i].min(),sensitivity_high=values[:,i].max()))
        for k,condition in enumerate(['original','jpeg80','resize200','resize200_jpeg80']):
            differences=[auc(task,target,condition,'layer_19',alpha)-auc(task,target,condition,'final_768',alpha) for alpha in [.1,1.,10.]]
            axes[1].errorbar([k+(j-.5)*.18],[differences[1]],yerr=[[differences[1]-min(differences)],[max(differences)-differences[1]]],fmt='o',color=COLORS[j],markersize=4,capsize=2)
            source.append(dict(panel='b',task=task,representation='layer19_minus_final',condition=condition,central_auc=differences[1],sensitivity_low=min(differences),sensitivity_high=max(differences)))
    axes[0].set(xlim=(.5,27),ylim=(0,104),xticks=[1,6,12,18,24,26],xticklabels=['1','6','12','18','24','最终'],yticks=[0,25,50,75,100],xlabel='CLIP层号 / 最终768维输出',ylabel='跨生成器 AUC（%）')
    axes[1].set(xlim=(-.5,3.5),ylim=(-10,40),xticks=range(4),xticklabels=['原图','统一\nJPEG80','统一\n200×200','统一尺寸\n+ JPEG80'],yticks=[-10,0,10,20,30,40],ylabel='第19层 − 最终特征（百分点）')
    axes[1].axhline(0,color='#969696',linewidth=.7,zorder=0)
    for letter,ax in zip('ab',axes):
        ax.text(-.1,1.12,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
        ax.grid(axis='y',color='#E5E5E5',linewidth=.5);ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([0],[0],color=color,label=d[2]) for color,d in zip(COLORS,DIRECTIONS)],loc='upper center',bbox_to_anchor=(.55,.995),ncol=2)
    fig.text(.09,.11,'小样本诊断：每来源训练96张、验证48张、测试96张；使用相同的归一化 Ridge 探针。',fontsize=8)
    fig.text(.09,.067,'实线/点：α=1；阴影/误差线：α∈{0.1,1,10}的敏感性范围。第19层为探索性示例。',fontsize=8)
    fig.text(.09,.024,'AUC描述分数排序；部分探针按已知生成器验证集选门槛后的平衡准确率仍接近50%。',fontsize=8)
    write('layer_contrast_source.csv',source)
    save(fig,'layer_and_processing_diagnostics')


if __name__=='__main__':main()
