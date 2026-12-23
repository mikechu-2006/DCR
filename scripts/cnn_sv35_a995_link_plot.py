"""Plot the fitted Old90 validation links, with a separate scale for large gaps."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.special import expit

root = Path(__file__).resolve().parents[1]
path = root / 'runs/cnn_p4_sv35/midtrain/evaluation/a995_link_val.json'
p = json.loads(path.read_text())['modes']['full04']['Old90']['calibration']
a = p['sat']['a']
b = a/8+p['sat']['c']
k, eps = p['noise']['k'], p['noise']['epsilon']


def curves(x):
    return [expit(x), expit(a*x/(1+b*x)), eps/2+(1-eps)*expit(k*x)]


plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1',
                     'text.color':'#172c40','xtick.color':'#465973','ytick.color':'#465973'})
fig, axs = plt.subplots(1, 2, figsize=(10,4.35), dpi=150)
fig.subplots_adjust(left=.075, right=.97, bottom=.19, top=.72, wspace=.26)
fig.text(.045,.91,'分差越大，模型有多大把握排对？',fontsize=18,weight='bold')
colors = ['#475569','#007979','#d97018']
for i, ax in enumerate(axs):
    x = np.linspace(0,2,301) if i==0 else np.linspace(2,8,401)
    for j,(y,name) in enumerate(zip(curves(x),['A   标准 BT','B   饱和公式','C   噪声地板'])):
        ax.plot(x,y,lw=[2.4,3,2.4][j],ls=['--','-','-.'][j],color=colors[j],label=name)
    ax.set(xlim=(x[0],x[-1]),ylim=(.5,.92) if i==0 else (.875,1.005))
    ax.set_xticks([0,.5,1,1.5,2] if i==0 else np.arange(2,9))
    ax.set_yticks([.5,.6,.7,.8,.9] if i==0 else [.88,.91,.94,.97,1.])
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#e3e9ee')
    ax.set_axisbelow(True)
    ax.set_title(['小分差','大分差   ·   纵轴放大'][i],loc='left',fontsize=12,pad=10,weight='bold')
    if i:
        ax.axvline(6,lw=1,color='#b6c3d3',zorder=0)
        for j,y in enumerate(curves(6)):
            ax.scatter(6,y,35,c=colors[j],edgecolor='white',zorder=3)
            ax.text(6.18,y-.006,f'{y:.2%}',color=colors[j],size=11,weight='bold',va='top')
fig.legend(*axs[0].get_legend_handles_labels(),loc='center right',bbox_to_anchor=(.99,.937),
           frameon=False,ncol=3,fontsize=11,handlelength=2.2,columnspacing=1.4)
fig.text(.5,.06,'校准后的标准化难度差  |x|',ha='center',size=12)
fig.savefig(root/'docs/figures/cnn_sv35_a995_link_simple.png')
