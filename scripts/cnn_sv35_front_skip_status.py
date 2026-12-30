"""Local progress view for the P0 local-feature skip-readout batch."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1] / 'runs/cnn_p4_sv35/gap_order/S24'
OUT = ROOT / 'front_skip'
NAMES = ['H60', 'P0', 'A2-160-P0', 'P0-R', 'P0-SKIP6', 'P0-SKIP456']
OLD = {'H60', 'P0', 'A2-160-P0'}
STAGES = [('warm', '预热'), ('joint', '联合'), ('extension', '续训'), ('budget', '终点')]
PAIRS = [('P0-R', 'P0'), ('P0-SKIP6', 'P0-R'), ('P0-SKIP456', 'P0-R'),
         ('P0-SKIP456', 'P0-SKIP6'), ('P0-R', 'H60'),
         ('P0-SKIP6', 'H60'), ('P0-SKIP456', 'H60')]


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
    lines = ['# S24 P0 local-feature skip readout 进度', '',
             f'上海时间 {now} 更新。P0-R 是同机 P0 对照；SKIP 读出只在 attention 存在的联合阶段起启用。', '',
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
    lines += ['', 'P0-SKIP6 使用注意力前的第 6 块；P0-SKIP456 使用第 4、5、6 块。',
              '每个来源先 LayerNorm，再过零初始化的线性头，残差加到原逐位置 r；平方聚合、OD 和 u 不变。', '',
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
    lines += ['', '完整结果见 `front_skip/`。训练在 84 号机 GPU0 上顺序运行。']
    temp = ROOT / 'logs' / 'front_skip_progress.tmp'
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(OUT / 'progress.md')


if __name__ == '__main__':
    main()
