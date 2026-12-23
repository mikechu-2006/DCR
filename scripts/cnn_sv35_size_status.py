"""Generate a local, read-only view of Size50 jobs and verified ensemble results."""
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]/'runs/cnn_p4_sv35/size50'
NAMES = ['H-P6','H-P0','H-P3','H-F32','H-W64']


def progress(name,seed,done):
    if (name+'/'+str(seed)) in done:
        return '复用' if name=='H-P6' else '已核验'
    log=ROOT/'logs'/f'{name}.{seed}.log'
    if not log.exists():
        return '排队'
    lines=log.read_text(errors='replace').splitlines()
    status='初始化'
    for s in lines:
        if 'Traceback (most recent call last)' in s:
            status='检查日志'
        m=re.search(r'/(warm|joint|bt/[012]) (\d+) (\d+) [012]$',s)
        if m:
            tag={'warm':'预热','joint':'联合','bt':'续训'}[m[1].split('/')[0]]
            status=f'{tag} {m[3]}/{m[2]}'
        if s.startswith(('Batch ','Step ')) and '/' in status:
            status=f"{tag} {s.split()[1]}/{status.split('/')[-1]}"
        if 'Verified ' in s and '/bt/' in s:
            status='待核验'
    return status


def main():
    report=json.loads((ROOT/'validation.json').read_text())
    now=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
    verified=len(report['audit'])-3
    lines=['# H60 后置卷积块和通道宽度实验','',
           f'上海时间 {now} 更新。新训练核验 {verified}/12，另复用 3 个 H60 基线。进度按最近同步的日志显示。','',
           '| 模型 | 种子 0 | 种子 1 | 种子 2 | 全量 NLL | 全量 ACC | 跨线 NLL | 跨线 ACC |',
           '|---|---|---|---|---:|---:|---:|---:|']
    for a in NAMES:
        cells=[a]+[progress(a,s,report['audit']) for s in range(3)]
        for mode in ('full','dan'):
            hit=[v for v in report['scores'] if v['arm']==a and v['mode']==mode and v['seed']=='ensemble']
            cells+=([f"{hit[0]['nll']:.6f}",f"{hit[0]['acc']:.3%}"] if hit else ['—','—'])
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','所有配置均以 H60 为基线。P0、P3、P6 为注意力后的块数。F32 仅将前两层缩至 32 通道，W64 仅将主干缩至 64 通道。只有三个种子全部核验后才填集成指标。','',
            '## 同一主干相对 P6 的全量验证变化','',
            '| 模型 | NLL 差 | 账号 95% 区间 | ACC 差（百分点） | 逐种子 NLL 差 |',
            '|---|---:|---|---:|---|']
    for a in NAMES[1:]:
        changes={v['metric']:v for v in report['contrasts'] if v['mode']=='full' and v['arm']==a and v['reference']==a[0]+'-P6'}
        if changes:
            v=changes['nll']
            diffs=' / '.join(f"{v['seed'+str(i)]:+.6f}" for i in range(3))
            lines.append(f"| {a} | {v['delta']:+.6f} | [{v['low']:+.6f}, {v['high']:+.6f}] | {100*changes['acc']['delta']:+.3f} | {diffs} |")
    lines+=['','NLL 差小于零表示改善。账号区间固定模型与校准。单网和集成明细见 [scores.csv](scores.csv)。']
    if report['contrasts']:
        lines+=['[完整差值及分时长结果](contrasts.csv)']
    temp=ROOT/'progress.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(ROOT/'progress.md')


if __name__=='__main__':
    main()
