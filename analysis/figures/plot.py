#!/usr/bin/env python3
"""Render one numeric figure per invocation; no inference or dataset access."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/figures'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statistics import mean, stdev

SLIDES=False
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#555555']
DOMAINS=['Overall','Urban','Rural']
NAMES={'quality':'A','road_iou':'IoU','cldice':'clDice','boundary_iou':'BIoU'}
plt.rcParams.update({'font.size':14,'axes.titlesize':17,'axes.labelsize':15,'legend.fontsize':11,
 'xtick.labelsize':13,'ytick.labelsize':13,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})


def rows(name):
    with (ROOT/'results/figures_data'/(name+'.csv')).open() as f:return list(csv.DictReader(f))


def curve(ax,data,x,y,label,color,band=False):
    xs=sorted(set(float(r[x]) for r in data));ys=[];std=[]
    for t in xs:
        values=[float(r[y]) for r in data if float(r[x])==t]
        ys.append(mean(values));std.append(stdev(values) if len(values)>1 else 0.)
    ax.plot(xs,ys,'o-',label=label,color=color,lw=2,ms=5)
    if band:ax.fill_between(xs,[a-b for a,b in zip(ys,std)],[a+b for a,b in zip(ys,std)],color=color,alpha=.12)
    ax.grid(alpha=.2)


def k_curves(components=False):
    data=rows('k_curves');metrics=['road_iou','cldice','boundary_iou'] if components else ['quality']
    fig,axes=plt.subplots(len(metrics),3,figsize=(14,4.3*len(metrics)),squeeze=False)
    for i,m in enumerate(metrics):
        for j,domain in enumerate(DOMAINS):
            ax=axes[i,j]
            for color,label in zip(COLORS,['E0','CD s0','TVS s1']):
                sub=[r for r in data if r['metric']==m and r['domain']==domain and r['config']==label]
                curve(ax,sub,'K','value',label,color)
            ax.set(title=domain,xlabel='Refinement steps K',ylabel=NAMES[m],xticks=[0,1,2,4,8])
    axes[0,0].legend()
    fig.suptitle('Val-rep (835 images); K=0: A1-i s0 D4 TTA draft',fontsize=18)
    note(fig,'TVS: Train + Val-sel training; seed chosen on Val-rep (optimistic). E0/CD: Train only.')
    return fig


def note(fig,text):
    fig.text(.02,.012,text,fontsize=10,color='#444444')
    fig.tight_layout(rect=(0,.05,1,.94))


def quality_time():
    data=rows('quality_time');fig,ax=plt.subplots(figsize=(11,5.5))
    for color,label in zip(COLORS,['E0','CD s0','TVS s1']):
        sub=[r for r in data if r['config']==label]
        curve(ax,sub,'milliseconds_per_image','A',label,color)
        if label=='E0':
            for row in sub:
                ax.annotate('K='+row['K'],(float(row['milliseconds_per_image']),float(row['A'])),
                            xytext=(3,-16),textcoords='offset points',fontsize=11)
    ax.set(title='Quality versus shared refiner model time',xlabel='Refiner time (ms/image), L40S',
           ylabel='Val-rep Overall A',xlim=(0,25),xticks=[0,6,12,18,24])
    ax.legend()
    fig.text(.02,.015,'L40S; same refiner architecture/per-step cost; all curves share E0 synchronized model times.\n'
             'Encoder/I/O excluded. TVS includes Val-sel training and Val-rep seed selection (optimistic).',fontsize=10)
    fig.tight_layout(rect=(0,.11,1,.95))
    return fig


def holdout():
    data=rows('holdout');fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    for ax,domain in zip(axes,DOMAINS):
        for color,label in zip(COLORS,['Held-out Train','Val-sel']):
            sub=[r for r in data if r['domain']==domain and r['split']==label];curve(ax,sub,'epoch','L',label,color)
            best=max(sub,key=lambda r:float(r['L']));x=int(best['epoch']);y=float(best['L'])
            ax.scatter([x],[y],marker='*',s=160,color=color,zorder=5)
            ax.annotate('best '+str(x),(x,y),xytext=(4,8),textcoords='offset points',fontsize=11,color=color)
        ax.set(title=domain,xlabel='Epoch',ylabel='L',xticks=[1,3,5,7,10])
    axes[0].legend(loc='lower left');note(fig,'HO seed0. Held-out Train:200 images; Val-sel:834. L=0.2 A1 + 0.2 A2 + 0.6 A4. Descriptive diagnostic.')
    return fig


def interventions():
    data=[r for r in rows('interventions') if r['domain']=='Overall'];fig,axes=plt.subplots(1,2,figsize=(14,5.4))
    labels=['Original','Inference reset-state','Inference y0 feedback + residual reset','y0 feedback; keep residual','Retrained reset-state','Single-step training']
    for color,label in zip(COLORS,labels):
        for ax in axes:curve(ax,[r for r in data if r['config']==label],'K','A',label,color,band=True)
    for ax in axes:ax.set(xlabel='Refinement steps K',ylabel='Val-rep Overall A',xticks=[0,1,2,4,8])
    axes[0].set_title('Full range');axes[1].set(title='Detail view (clipped)',ylim=(.515,.55))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,.065),fontsize=11)
    fig.subplots_adjust(bottom=.36,top=.88,wspace=.28)
    fig.text(.02,.015,'v2 + linear draft (no TTA); three seeds, sample mean +/- SD (ddof=1). Repeated steps shown for single-step-trained model.',fontsize=10)
    return fig


def leaderboard():
    data=rows('leaderboard');fig,axes=plt.subplots(2,4,figsize=(17,8))
    for i,split in enumerate(['Clean','Stress']):
        for j,metric in enumerate(['A','IoU','clDice','BIoU']):
            ax=axes[i,j]
            for color,label in zip(COLORS,['Midway v2','e6 s0','TVS s1 + TTA']):
                curve(ax,[r for r in data if r['config']==label and r['split']==split],'K',metric,label,color)
            ax.set(title=f'{split}: {metric}',xlabel='K',ylabel='Percentage points',xticks=[1,2,4])
    axes[0,0].legend(fontsize=10)
    note(fig,'Public test components rounded to0.01 percentage points. A=0.5 IoU+0.3 clDice+0.2 BIoU. Supplied snapshot:2026-12-02.')
    return fig


def slide_theme(fig,name):
    """Only presentation changes; all plotted values and line colors are retained."""
    from matplotlib.text import Text
    background='#2B2B2B';fig.set_size_inches(16,9);fig.set_facecolor(background)
    for text in fig.findobj(Text):
        text.set_color('white');text.set_fontsize(max(text.get_fontsize(),14))
    for ax in fig.axes:
        ax.set_facecolor(background)
        ax.xaxis.label.set_fontsize(20);ax.yaxis.label.set_fontsize(20);ax.title.set_fontsize(22)
        ax.tick_params(colors='white',labelsize=18)
        for spine in ax.spines.values():spine.set_color('white')
        ax.grid(color='white',alpha=.15)
    legends=[*fig.legends,*[ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]]
    for legend in legends:
        legend.get_frame().set_facecolor(background);legend.get_frame().set_edgecolor('white')
        for text in legend.get_texts():text.set_color('white');text.set_fontsize(16)
    for text in fig.texts:
        text.set_color('white')
        if text.get_position()[1]<.1:text.set_fontsize(12)
    if name=='interventions':fig.subplots_adjust(bottom=.30,top=.90,wspace=.22)
    else:fig.tight_layout(rect=(0,.11,1,.94))


def main():
    global OUT,SLIDES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure',required=True,choices=['k_curves','k_components','quality_time','holdout','interventions','leaderboard'])
    parser.add_argument('--slides',action='store_true',help='Dark 16:9 copy under runs/figures/slides')
    args=parser.parse_args();SLIDES=args.slides;start=perf_counter()
    if SLIDES:OUT=OUT/'slides'
    OUT.mkdir(parents=True,exist_ok=True)
    fig={'k_curves':lambda:k_curves(False),'k_components':lambda:k_curves(True),'quality_time':quality_time,
         'holdout':holdout,'interventions':interventions,'leaderboard':leaderboard}[args.figure]()
    if SLIDES:slide_theme(fig,args.figure)
    for ext in ['png','svg']:fig.savefig(OUT/(args.figure+'.'+ext),dpi=300,facecolor='#2B2B2B' if SLIDES else 'white')
    plt.close(fig);elapsed=perf_counter()-start
    print(f'FIGURE {args.figure} seconds={elapsed:.3f}')
    if elapsed>60:raise RuntimeError('Exceeded one-minute figure budget')


if __name__=='__main__':main()
