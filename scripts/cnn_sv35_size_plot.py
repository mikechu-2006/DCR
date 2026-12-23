"""Draw ensemble and single-seed contrasts separately on the original validation set."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'runs/cnn_p4_sv35/size50'
OUTPUT = BASE / 'docs/figures/cnn_sv35_size50.png'


def main():
    df = pd.read_csv(DATA/'contrasts.csv')
    table = df[(df['mode']=='full') & (df.metric=='nll') & (df.reference=='H-P6')].set_index('arm')
    order = ['H-P0','H-P3','H-F32','H-W64']
    labels = ['P0   后置 0 块', 'P3   后置 3 块', 'F32   前端 32 维', 'W64   主干 64 维']
    teal, orange, ink = '#145E75','#BE5026','#193645'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':12, 'text.color':ink,
                         'axes.titleweight':'bold', 'axes.edgecolor':'#C6D3D8',
                         'axes.labelcolor':ink, 'axes.titlecolor':ink, 'ytick.color':ink, 'xtick.color':ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8,5.05),sharey=True)
    fig.subplots_adjust(left=.168,right=.966,top=.72,bottom=.27,wspace=.14)
    for ax,title in zip((left,right),('三网集成和账号 95% 区间','各个种子的单网结果')):
        ax.set_title(title,loc='left',pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#E2EBED')
        ax.axvline(0,color=ink,linewidth=1.2)
        ax.axhline(1.5,color='#CDDDE0',lw=.9)
        ax.spines[['top','left','right']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=12)
        ax.set_ylim(3.6,-.65)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:+.3f}' if x else '0'))
    left.set_yticks(range(4),labels)
    left.set_xlim(-.0012,.0053)
    right.set_xlim(-.0068,.0125)
    right.set_xticks([-.006,-.003,0,.003,.006,.009,.012])
    for i,k in enumerate(order):
        r = table.loc[k]
        c = teal if i<2 else orange
        left.errorbar(r.delta,i,xerr=[[r.delta-r.low],[r.high-r.delta]],color=c,fmt='o',lw=2.3,ms=7,capsize=5)
        for s,(color,marker) in enumerate(zip([teal,orange,'#7552A5'],['o','s','^'])):
            right.scatter(r['seed'+str(s)],i+(s-1)*.12,s=56,marker=marker,color=color,label=f'种子 {s}' if i==0 else None)
    right.legend(loc='lower center',bbox_to_anchor=(.5,1.13),ncol=3,frameon=False,handletextpad=.3,columnspacing=1.2)
    fig.text(.042,.902,'H60    缩短后段与缩窄通道的影响',fontsize=19,weight='bold')
    fig.text(.042,.112,'横轴为相对原结构 P6 的全量验证 NLL 差。负值更好，正值更差。左右两图横轴范围不同。',fontsize=11)
    fig.text(.042,.046,'集成先平均三个种子的 d 和 u，再进行折外校准。区间固定模型与校准参数，按账号配对重采样 2,000 次。',fontsize=10,color='#486473')
    fig.savefig(OUTPUT,dpi=155)
    plt.close(fig)


if __name__=='__main__':
    main()
