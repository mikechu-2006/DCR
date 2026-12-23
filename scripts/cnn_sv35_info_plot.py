"""Plots of the frozen Old90 phase-one measurements. Read aggregate results only."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]/'runs/cnn_p4_sv35/info_phase1'
OUT=ROOT/'figures'
MODELS=['H60','A2-160']
C=['#125D80','#CA5126']
TEXT='#192E39'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':TEXT,
                     'axes.labelcolor':TEXT,'axes.titleweight':'bold','axes.titlepad':12,
                     'xtick.color':TEXT,'ytick.color':TEXT,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#C3D1D8','axes.unicode_minus':False,
                     'grid.color':'#DDE6E8','axes.axisbelow':True,'lines.linewidth':2})


def finish(fig,title,caption,name):
    fig.text(.055,.95,title,weight='bold',fontsize=18,va='top')
    fig.text(.055,.045,caption,fontsize=10,va='bottom',color='#435E70')
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def gradient():
    df=pd.read_csv(ROOT/'curves.csv')
    t=df.lag_ms.to_numpy()
    fig,axes=plt.subplots(2,2,figsize=(13,8.7))
    fig.subplots_adjust(top=.825,left=.09,right=.973,bottom=.155,hspace=.56,wspace=.22)
    for ax in axes.flat:
        ax.grid(axis='y')
    for j,key in enumerate(['h6','r']):
        ax=axes[0,j]
        for m,c in zip(MODELS,C):
            y=df[m+'_'+key].to_numpy()
            keep=abs(t)<=1500
            ax.plot(t[keep],100*y[keep],label=m,color=c,lw=1.55)
        ax.set_title(('注意力前的 h6','最终局部分数 r')[j]+'   ·   中心前后 1.5 秒',loc='left')
        ax.set_xlabel('相对中心的时间（ms）')
        ax.set_xlim(-1500,1500)
        ax.set_yscale('log')
        ax.set_ylim(.001,10)
        ax.set_ylabel('每 10 ms 的梯度占比（%，对数轴）')
        ax.legend(frameon=False)
    for j,m in enumerate(MODELS):
        ax=axes[1,j]
        for key,color in [('hA','#989A55'),('h12','#76448D'),('r',C[j])]:
            vals=df[m+'_'+key].to_numpy()[1:].reshape(-1,50).sum(1)
            ax.plot(np.arange(-29.75,30,.5),vals*100,color=color,label=key,lw=1.8)
        ax.set_title(m+'   ·   长程敏感度',loc='left')
        ax.set_xlim(-30,30)
        ax.set_yscale('log')
        ax.set_ylim(.02,50)
        ax.set_xlabel('过去 ← 相对时间（秒） → 未来')
        ax.set_ylabel('每 0.5 秒的梯度占比（%，对数轴）')
        ax.legend(frameon=False,ncol=3,loc='upper right',columnspacing=.85,handlelength=1.3)
    finish(fig,'01    同一个音符受哪些时间位置影响？',
           '相同 96 张验证谱，各取一个按键。对 12 路输入的绝对梯度逐谱归一，再平均三种子。隐藏向量用 4 次随机投影，r 直接求导。','gradient')


def edits():
    gap=pd.read_csv(ROOT/'edits/mean.csv').query("experiment=='gap'")
    fig,axs=plt.subplots(1,2,figsize=(13,5.1))
    fig.subplots_adjust(top=.73,left=.075,right=.975,bottom=.24,wspace=.22)
    for ax,key,label in zip(axs,'rd',['第二个按键的局部分数 r','整段聚合难度 d']):
        for m,c in zip(MODELS,C):
            d=gap.loc[gap.architecture==m]
            ax.plot(d.gap_ms,d[key],color=c,marker='o',ms=4,label=m)
            ax.fill_between(d.gap_ms,d[key+'_min'],d[key+'_max'],color=c,alpha=.105)
        ax.grid(axis='y')
        ax.axhline(0,color=TEXT,lw=.9)
        ax.set_xscale('log',base=2)
        ax.set_xticks([20,40,60,80,120,160,240,320,480,640,800],
                      labels=[20,40,60,80,120,160,240,320,480,640,800])
        ax.set_xlabel('两个音符的间隔（ms，对数轴）')
        ax.set_ylabel('同轨减异轨（原始分）')
        ax.set_title(label,loc='left')
        ax.legend(frameon=False)
    finish(fig,'02    同轨重复与异轨交替的分差',
           '4 个真实短键谱片段，2 种相位，16 种有序轨道搭配。实线为三种子均值，阴影为种子范围。纵轴是模型响应，未使用玩家成绩。','edits')


def decode():
    df=pd.concat([pd.read_csv(ROOT/n) for n in ('decode.csv','note_kind.csv')],ignore_index=True)
    keys=['chord_size','head_single','active_holds','remaining_hold_ms','same_gap_ms','other_gap_ms',
          'count_200ms','count_1s','count_5s','count_10s','count_20s','count_2to20s','since_rest_ms']
    labels=['和弦轨道数','单键是否为长条头','持续中的长条数','最晚长条尾间隔','同轨前键间隔','异轨前键间隔',
            '过去 200 ms 键数','过去 1 秒键数','过去 5 秒键数','过去 10 秒键数','过去 20 秒键数','过去 2–20 秒键数','距上次休息时间']
    layers=['h0','h2','h4','h6','hA','h9','h12']
    fig,axs=plt.subplots(1,2,figsize=(13,6.8))
    fig.subplots_adjust(top=.8,left=.15,right=.976,bottom=.16,wspace=.11)
    for j,ax in enumerate(axs):
        x=df.loc[df.arch==MODELS[j]].pivot_table(index='target',columns='layer',values='r2').loc[keys,layers].to_numpy()
        ax.imshow(x,aspect='auto',cmap=LinearSegmentedColormap.from_list('probe',['#F0F5F6','#86C8C3','#105470']),vmin=0,vmax=1)
        for (i,k),v in np.ndenumerate(x):
            ax.text(k,i,f'{v:.2f}',va='center',ha='center',color='white' if v>.71 else TEXT)
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(len(layers)),layers)
        ax.set_yticks(np.arange(len(keys)),labels if j==0 else [])
        ax.tick_params(length=0,pad=7)
        ax.axvline(3.5,color='white',lw=3)
        ax.set_title(MODELS[j],loc='left')
    finish(fig,'03    从单个位置的隐藏向量能读出什么？',
           '验证 R²（三种子平均），颜色越深越容易线性恢复。每个探针使用相同训练谱和验证谱，白线位于注意力层插入处。','decode')


def widths():
    d=pd.read_csv(ROOT/'pca.csv')
    keys=['conv1','conv2','h0','h3','h6','hA','h9','h12']
    fig,axs=plt.subplots(1,2,figsize=(13,5.5))
    fig.subplots_adjust(top=.76,left=.07,right=.97,bottom=.22,wspace=.22)
    for j,ax in enumerate(axs):
        x=d.loc[d.arch==MODELS[j]].pivot_table(index='layer',columns='k',values='centered_rms').loc[keys]
        for k,c in zip([16,32,48,64],['#C55329','#12637E','#528B55','#987A9E']):
            ax.plot(keys,x[k]*100,marker='o',color=c,label=f'{k} 维')
        ax.set_title(MODELS[j],loc='left')
        ax.grid(axis='y')
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_ylabel('分数变化的标准差 / 原分数标准差')
        ax.legend(frameon=False,ncol=2)
    for ax in axs:
        ax.set_ylim(top=max(a.get_ylim()[1] for a in axs)*1.15 if ax is axs[0] else axs[0].get_ylim()[1])
    finish(fig,'04    在单层压缩特征后，整谱难度改变多少？',
           '逐层独立干预，保留训练谱的前 k 个主成分后恢复原维度。每次仅改动一层，比较相同 192 张验证谱的 d，先去掉整体平移。','pca')


def heads():
    d=pd.read_csv(ROOT/'readouts.csv')
    fig,axs=plt.subplots(1,2,figsize=(13,5.3))
    fig.subplots_adjust(top=.75,left=.075,right=.97,bottom=.22,wspace=.23)
    keys=['h6','hA','h9','h12']
    for ax,mode in zip(axs,['full','dan']):
        for m,c in zip(MODELS,C):
            v=d[(d.arch==m)&(d['mode']==mode)&(d.seed=='ensemble')].set_index('layer').loc[keys]
            ax.plot(keys,v.nll,marker='o',ms=7,color=c,label=m)
        ax.set_title('全部比较' if mode=='full' else '跨过 96.5% 准度线的比较',loc='left')
        ax.grid(axis='y')
        ax.set_ylabel('验证折外 NLL（越低越好）')
        ax.legend(frameon=False)
    finish(fig,'05    在哪一层可以直接读出难度？',
           '同一套 97 参数的独立读出，冻结主干且不使用原始难度头与 u。先平均三种子分数，再按谱面集交叉校准。','readout')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='*')
    options={'gradient':gradient,'edits':edits,'decode':decode,'pca':widths,'readout':heads}
    for name in parser.parse_args().names or options:
        options[name]()
