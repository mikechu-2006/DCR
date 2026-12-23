"""Plot validation sensitivity and model differences from aggregate tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hashlib
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[1]
data=root/'runs/cnn_p4_sv35/front50/diagnostics'
out=root/'docs/figures'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                     'axes.spines.right':False,'axes.spines.top':False,'font.size':11,
                     'text.color':'#192f44','axes.labelcolor':'#192f44','axes.edgecolor':'#999999',
                     'xtick.color':'#425264','ytick.color':'#425264'})
colors={'P0':'#2454a5','D8':'#939daa','D16':'#8c65ad','S16':'#158771','S8':'#c34b16',
        'H60':'#252c43','A2-160':'#c01b65'}
hist=root/'runs/cnn_p4_sv35/info_phase1'
checks={line.split()[1]:line.split()[0] for line in (hist/'artifacts.sha256').read_text().splitlines()}
curves={}
with np.load(data/'S8_pre.npz') as ref:
    for arm in colors:
        if arm in ('H60','A2-160'):
            for stage,key in [('pre','h6'),('r','r')]:
                parts=[]
                for seed in range(3):
                    path=f'{arm}/{seed}/grad.npz'
                    assert hashlib.sha256((hist/path).read_bytes()).hexdigest()==checks[path]
                    with np.load(hist/path) as d:
                        for k in ('ids','tokens'):
                            np.testing.assert_array_equal(d[k],ref[k])
                        np.testing.assert_array_equal(d['lag_ms'],np.arange(-3000,3001)*10)
                        parts.append(d[key])
                curves[arm,stage]=(np.arange(-3000,3001)*10,np.mean(parts,axis=0))
        else:
            for stage in ('pre','r'):
                with np.load(data/f'{arm}_{stage}.npz') as d:
                    for k in ('ids','tokens'):
                        np.testing.assert_array_equal(d[k],ref[k])
                    curves[arm,stage]=(d['lag'],d['mass'].mean((0,1)))
fig,ax=plt.subplots(1,2,figsize=(13,6.3))
fig.subplots_adjust(left=.061,bottom=.215,top=.735,right=.97,wspace=.195)
summary=[]
for j,stage in enumerate(('pre','r')):
    a=ax[j]
    for arm,c in colors.items():
        lag,profile=curves[arm,stage]
        p=np.bincount(abs(lag)//10,weights=profile).cumsum()
        assert abs(p[-1]-1)<1e-6
        summary.append(dict(stage=stage,arm=arm,q50_ms=10*p.searchsorted(.5),
                            q90_ms=10*p.searchsorted(.9),q95_ms=10*p.searchsorted(.95),
                            q99_ms=10*p.searchsorted(.99),
                            mass140_180=profile[(abs(lag)>=140)&(abs(lag)<=180)].sum(),
                            gt640=profile[abs(lag)>640].sum(),gt8000=profile[abs(lag)>8000].sum()))
        x=np.arange(len(p))*(10 if j==0 else .01)
        line={'H60':(0,(1,2)),'A2-160':(0,(5,2))}.get(arm,'-')
        a.plot(x,p,color=c,label=arm+('（旧）' if arm in ('H60','A2-160') else ''),
               ls=line,lw=2.5 if arm in ('S8','P0','A2-160') else 1.7)
    a.grid(axis='y',color='#e4eaef')
    a.set_ylim(0,1.023)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    if j==0:
        a.set(xlim=(0,960),xticks=np.arange(0,961,160),xlabel='距中心的时间半径（ms）')
        a.axvline(640,color='#556e80',linestyle=':',zorder=0)
        a.text(666,.67,'±640 ms 以内',fontsize=10)
        a.set_title('进入注意力前的 96 维向量',loc='left',pad=11)
    else:
        a.set(xlim=(0,30),xticks=[0,4,8,12,16,20,24,28],xlabel='距中心的时间半径（秒）')
        a.text(16,.46,'±8 秒以外',fontsize=10)
        a.set_title('完整网络的局部分数 r',loc='left',pad=11)
    for i,arm in enumerate(('S8','P0','A2-160','H60')):
        item=next(r for r in summary if r['arm']==arm and r['stage']==stage)
        share=1-item['gt640'] if not j else item['gt8000']
        a.text(666 if not j else 16,(.57 if not j else .37)-.089*i,arm,color=colors[arm])
        a.text(940 if not j else 25,(.57 if not j else .37)-.089*i,f'{share:.2%}',ha='right',color=colors[arm])
pd.DataFrame(summary).to_csv(data/'gradient_comparison.csv',index=False)
fig.text(.06,.92,'从中心向两侧累加的输入梯度占比',fontsize=18,weight='bold')
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.05,.897),ncol=7,frameon=False,columnspacing=1.65)
fig.text(.06,.077,'同一批 96 张验证谱，每谱一个起音位置，三种子平均。纵轴为半径内归一化绝对梯度之和。两图的横轴单位不同。',color='#506577',fontsize=10)
fig.text(.06,.03,'虚线和点线为旧协议，保留六个后置卷积块。实线为 Front50，注意力后直接读出。',color='#506577',fontsize=10)
fig.savefig(out/'cnn_sv35_front50_gradient.png',dpi=160)
plt.close(fig)

groups={'all':'全量','dense_with_burst_high':'高密度且高爆发','burst_high':'高爆发','burst_low':'低爆发','repeat_high':'同轨快连多','repeat_low':'无同轨快连','chord_high':'多押多','chord_low':'多押少','tap_only':'纯短键','hold50':'长条至少一半','short':'不超过 2 分钟','middle':'2 至 4 分钟','long':'超过 4 分钟'}
arms=['D8','D16','S8','S16','P6']
table=pd.read_csv(data/'groups.csv').query('metric=="nll"').set_index('group').loc[list(groups)]
x=table[arms].sub(table.P0,axis=0)*1000
fig,axes=plt.subplots(1,2,figsize=(10.5,8.4),gridspec_kw={'width_ratios':[5,1]})
fig.subplots_adjust(left=.224,top=.79,bottom=.135,right=.97,wspace=.085)
cmap=LinearSegmentedColormap.from_list('loss',['#01685c','#f7fafc','#bb4c20'])
old=table[['A2']].sub(table.H60,axis=0)*1000
for j,(ax,mat) in enumerate(zip(axes,[x,old])):
    ax.imshow(mat,cmap=cmap,vmin=-12,vmax=12,aspect='auto')
    ax.set_xticks(np.arange(mat.shape[1]),['A2-160'] if j else arms)
    ax.xaxis.tick_top()
    if not j:
        ax.set_yticks(np.arange(len(x)),groups.values())
    else:
        ax.set_yticks([])
    ax.tick_params(length=0,pad=9)
    ax.set_title('相对旧 H60' if j else '相对 P0',fontsize=12,pad=13,weight='bold')
    for i,row in enumerate(mat.to_numpy()):
        for k,v in enumerate(row):
            ax.text(k,i,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>8 else '#142c40')
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.text(.051,.936,'各类谱面的验证 NLL 差值 × 1000',fontsize=18,weight='bold')
fig.text(.051,.89,'绿色为改善，橙色为退步。每对谱面都要求双方满足该行条件。',fontsize=11)
fig.text(.051,.072,'左表以 P0 为对照，右表用旧协议下的 H60 作对照。两表颜色刻度相同，数值不能用于跨协议排名。',fontsize=10)
fig.text(.051,.034,'所有分数均为三网集成。各行会重叠，颜色深浅表示差值大小，不能据此判断统计显著性。',fontsize=10)
fig.savefig(out/'cnn_sv35_front50_types.png',dpi=150)
