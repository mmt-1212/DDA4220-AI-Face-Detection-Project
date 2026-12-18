"""Render the interaction of training treatment and training real pool, within test view."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
P=Path(__file__).resolve().parent
x=pd.read_csv(P/'by_source_pct.csv').set_index(['direction','view','experiment','head','source'])
iv=pd.read_csv(P/'paired_intervals_pp.csv').set_index(['direction','view','source','contrast'])
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':12,'axes.unicode_minus':True,'svg.fonttype':'path','text.color':'#18222b','xtick.color':'#253549','ytick.color':'#42576b'})
colors=['#215e92','#ad4915']
pools=[('E0','E1'),('E2','E3')]
for v,t in [('O','original images'),('U','standardized images')]:
    fig,axs=plt.subplots(2,3,figsize=(12.0,7.6))
    fig.subplots_adjust(top=.755,bottom=.127,left=.105,right=.971,hspace=.61,wspace=.23)
    fig.text(.04,.943,'Fusion performance on '+t,fontsize=21,weight='bold')
    fig.text(.04,.895,'Each line holds the training real pool fixed. Moving right adds the 192 × 192 crop and JPEG 90 step before augmentation.',fontsize=12.3)
    keys=[Line2D([],[],marker='o',color=colors[0],lw=2.3,label='IMDB only  (E0 to E1)'),Line2D([],[],color=colors[1],marker='s',lw=2.3,ls='--',label='IMDB + FFHQ  (E2 to E3)')]
    fig.legend(handles=keys,loc='center left',frameon=False,bbox_to_anchor=(.029,.849),ncol=2,fontsize=12.3,handlelength=2.9)
    for i,(d,f,label,fake) in enumerate([('stargan','vqgan','A','VQGAN'),('vqgan','stargan','B','StarGAN')]):
        for j,(src,title) in enumerate([('celeba','CelebA false positives'),(f,fake+' detection'),('sd15','SD1.5 detection')]):
            ax=axs[i,j]
            dd=iv.loc[(d,v,src,'interaction'),'delta_pp']
            ax.set_title(title+' (%)',weight='bold',fontsize=13.6,pad=9)
            ax.set(xlim=(-.43,1.43),ylim=(-4,104),xticks=[0,1],xticklabels=['Original','Standardized'],yticks=[0,25,50,75,100])
            ax.set_axisbelow(True)
            ax.grid(axis='y',lw=.8,color='#dce3e9')
            ax.tick_params(axis='both',length=0,pad=4,labelsize=10.8)
            for spine in ax.spines.values():spine.set_visible(False)
            if j==0:
                ax.set_ylabel(label+'   '+('StarGAN' if i==0 else 'VQGAN')+' train',fontsize=13.5,weight='bold',labelpad=11)
            ys=[]
            for z,(a,b) in enumerate(pools):
                q=[x.loc[(d,v,e,'fusion',src)] for e in (a,b)]
                y=[r['mean'] for r in q];ys.append(y)
                ax.errorbar([0,1],y,yerr=[r['sd'] for r in q],color=colors[z],lw=2.2,capsize=3.6,elinewidth=1.25,ls=['-','--'][z],marker=['o','s'][z],mec='white',mew=.85,ms=7.5,zorder=2+z)
            for side in (0,1):
                py=[y[side] for y in ys]
                center=sum(py)/2
                positions=py.copy()
                if abs(py[0]-py[1])<11:
                    center=min(max(center,6),94)
                    sign=1 if py[0]>py[1] else -1
                    positions=[center+6*sign,center-6*sign]
                for z in (0,1):
                    ax.text(-.07 if side==0 else 1.07,positions[z],f'{py[z]:.1f}',ha='right' if side==0 else 'left',va='center',color=colors[z],fontsize=11.1,weight='bold')
            ax.text(.5,-.249,f'Interaction  {dd:+.2f} pp',ha='center',transform=ax.transAxes,fontsize=11.5)
    fig.text(.04,.022,'Means and sample SD over three seeds. Interaction = (E3 − E2) − (E1 − E0) in percentage points. Lower false positives and higher detection are better.',fontsize=10.65)
    for ext in ['png','svg']:
        fig.savefig(P/f'interactions_{v}.{ext}',dpi=195,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
