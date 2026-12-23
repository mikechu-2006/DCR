"""Local progress view for the S24 architecture matrix."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1] / 'runs/cnn_p4_sv35/gap_order/S24'
OUT = ROOT / 'front_scales'
NAMES = ['H60', 'A2-160', 'P0', 'A2-160-P0', 'S8', 'C640']
NEW = set(NAMES[1:])
STAGES = [('warm', '预热'), ('joint', '联合'), ('extension', '续训'), ('budget', '终点')]
PAIRS = [('A2-160', 'H60'), ('A2-160-P0', 'P0'), ('P0', 'H60'),
         ('A2-160-P0', 'A2-160'), ('S8', 'P0'), ('C640', 'S8')]


def folder(name, seed, stage):
    base = ROOT if name == 'H60' else ROOT / name
    if stage == 'budget':
        return base / 'to90' / str(seed)
    if stage == 'extension':
        return base / 'D/bt' / str(seed)
    return base / 'D/A' / str(seed) / stage


def progress(name, seed):
    if name == 'H60':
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
    metrics = {}
    if report:
        metrics = report['full']['groups']['all']['metrics']
    lines = ['# S24 结构消融第一批进度', '',
             f'上海时间 {now} 更新。每网约 90 万对，三种子集成；H60 复用 S24。', '',
             '| 模型 | 种子 0 | 种子 1 | 种子 2 | 全量 NLL | 全量 ACC | 跨线 NLL | 跨线 ACC |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for name in NAMES:
        cells = [name] + [progress(name, seed) for seed in range(3)]
        for mode in ('full', 'dan'):
            nll = metrics.get(f'{name}.ensemble.nll') if mode == 'full' else None
            acc = metrics.get(f'{name}.ensemble.acc') if mode == 'full' else None
            if mode == 'dan' and report:
                dm = report['dan']['groups']['all']['metrics']
                nll = dm.get(f'{name}.ensemble.nll')
                acc = dm.get(f'{name}.ensemble.acc')
            cells += ([f'{nll:.6f}', f'{acc:.3%}'] if nll is not None else ['—', '—'])
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '只有全部种子与阶段完成后才填终点指标。前期阶段文件为',
              '`front_scales/validation.{warm,joint,extension,budget}.json`。', '',
              '## 全量终点变化，前者减后者', '',
              '| 模型 | NLL 差 | 账号 95% 区间 | ACC 差（百分点） |',
              '|---|---:|---|---:|']
    if report:
        for a, b in PAIRS:
            delta = metrics.get(f'{a}.ensemble.nll', 0) - metrics.get(f'{b}.ensemble.nll', 0)
            acc = metrics.get(f'{a}.ensemble.acc', 0) - metrics.get(f'{b}.ensemble.acc', 0)
            if a in report['arms'] and b in report['arms']:
                pairs = report['full']['groups']['all'].get('account95', {}).get(
                    f'{a}.ensemble.nll-{b}.ensemble.nll')
                ci = f'[{pairs[0]:+.6f}, {pairs[1]:+.6f}]' if pairs else '待算'
                lines.append(f'| {a} − {b} | {delta:+.6f} | {ci} | {100 * acc:+.3f} |')
    lines += ['', '完整结果见 `front_scales/`。训练在 27 号机三张 3090 上进行。']
    temp = ROOT / 'logs' / 'front_scales_progress.tmp'
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(OUT / 'progress.md')


if __name__ == '__main__':
    main()
