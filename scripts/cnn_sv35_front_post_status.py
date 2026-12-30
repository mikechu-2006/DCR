"""Local progress view for the second S24 architecture batch."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1] / 'runs/cnn_p4_sv35/gap_order/S24'
OUT = ROOT / 'front_post'
NAMES = ['H60', 'S8', 'C640', 'S8-2', 'C640-2',
         'S8-post', 'C640-post', 'S8-2-post', 'C640-2-post']
OLD = {'H60', 'S8', 'C640'}
STAGES = [('warm', '预热'), ('joint', '联合'), ('extension', '续训'), ('budget', '终点')]
PAIRS = [('S8-post', 'S8'), ('C640-post', 'C640'),
         ('S8-2', 'S8'), ('C640-2', 'C640'),
         ('S8-2-post', 'S8-2'), ('C640-2-post', 'C640-2'),
         ('S8-2-post', 'S8-post'), ('C640-2-post', 'C640-post'),
         ('S8-post', 'H60'), ('C640-post', 'H60')]


def folder(name, seed, stage):
    base = ROOT if name == 'H60' else ROOT / name
    if stage == 'budget':
        return base / 'to90' / str(seed)
    if stage == 'extension':
        return base / 'D/bt' / str(seed)
    return base / 'D/A' / str(seed) / stage


def progress(name, seed):
    if name in OLD:
        return '复用'
    done = [label for stage, label in STAGES
            if (folder(name, seed, stage) / 'result.json').exists()]
    if len(done) == len(STAGES):
        return '已核验'
    if done:
        return f'{done[-1]}完成'
    log = ROOT / 'logs' / f'{name}.{seed}.log'
    if not log.exists():
        return '排队'
    lines = [line for line in log.read_text(errors='replace').splitlines() if line.strip()]
    if any('Traceback (most recent call last)' in line for line in lines):
        return '检查日志'
    return '运行中'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
    path = OUT / 'validation.budget.json'
    report = json.loads(path.read_text()) if path.exists() else None
    metrics = report['full']['groups']['all']['metrics'] if report else {}
    dan = report['dan']['groups']['all']['metrics'] if report else {}
    lines = ['# S24 结构消融第二批进度', '',
             f'上海时间 {now} 更新。每个新结构三种子，每网约 90 万对；H60、S8、C640 复用第一批。', '',
             '| 模型 | 种子 0 | 种子 1 | 种子 2 | 全量 NLL | 全量 ACC | 跨线 NLL | 跨线 ACC |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for name in NAMES:
        cells = [name] + [progress(name, seed) for seed in range(3)]
        cells += ([f"{metrics[f'{name}.ensemble.nll']:.6f}",
                   f"{metrics[f'{name}.ensemble.acc']:.3%}",
                   f"{dan[f'{name}.ensemble.nll']:.6f}",
                   f"{dan[f'{name}.ensemble.acc']:.3%}"]
                  if f'{name}.ensemble.nll' in metrics else ['—', '—', '—', '—'])
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', 'S8/C640 其后半为相同膨胀率序列的副本；S8-2/C640-2 的近支路保留在各自前后半的最后两块。', '',
              '## 全量终点变化，前者减后者', '',
              '| 模型 | NLL 差 | 账号 95% 区间 | ACC 差（百分点） |',
              '|---|---:|---|---:|']
    if report:
        for a, b in PAIRS:
            if a not in report['arms'] or b not in report['arms']:
                continue
            delta = metrics[f'{a}.ensemble.nll'] - metrics[f'{b}.ensemble.nll']
            acc = metrics[f'{a}.ensemble.acc'] - metrics[f'{b}.ensemble.acc']
            pairs = report['full']['groups']['all'].get('account95', {}).get(
                f'{a}.ensemble.nll-{b}.ensemble.nll')
            ci = f'[{pairs[0]:+.6f}, {pairs[1]:+.6f}]' if pairs else '待算'
            lines.append(f'| {a} − {b} | {delta:+.6f} | {ci} | {100 * acc:+.3f} |')
    lines += ['', '完整结果见 `front_post/`。训练在 27 号机三张 3090 上进行。']
    temp = ROOT / 'logs' / 'front_post_progress.tmp'
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(OUT / 'progress.md')


if __name__ == '__main__':
    main()
