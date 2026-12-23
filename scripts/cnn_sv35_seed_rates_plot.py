"""Compare H60 learning rate profiles in units of the original joint peaks."""

from pathlib import Path
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_lr as lr, cnn_sv35_seed_linear as line  # noqa: E402
from scripts import cnn_sv35_seed_scheduler as sched  # noqa: E402


def schedules():
    traces = []
    for s in range(3):
        trace = sched.job.read(sched.ROOT / str(s) / "plateau/trace.json")
        x, y = [0, 5], [0, 100]
        for r in trace["records"]:
            t = r["step"] / trace["records"][-1]["step"] * 100
            x.extend([t, t])
            y.extend([100 * r["rate"], 100 * r["next_rate"]])
        traces.append((x, y))
    return traces


def draw():
    matplotlib.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fig.subplots_adjust(left=0.064, right=0.986, top=0.82, bottom=0.21, wspace=0.155)
    for ax, ticks in zip(axes, (np.arange(0, 101, 20), np.arange(0, 21, 5))):
        ax.set_yticks(ticks, [f"{t}%" for t in ticks])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, ticks[-1] * 1.05)
        ax.grid(axis="y", color="#dde4ed")
        ax.tick_params(length=0, pad=6, colors="#42546b")
        ax.spines[:].set_visible(False)
    ax, second = axes
    ax.set_title("联合训练　10 万 → 30 万对", loc="left", pad=16, fontweight="bold")
    second.set_title(
        "从同一终点续训　30 万 → 50 万对", loc="left", pad=16, fontweight="bold"
    )
    n = 3554
    dummy = torch.optim.AdamW(
        [dict(params=[torch.nn.Parameter(torch.zeros(()))], base_lr=1e-4)]
    )
    delayed = sched.Policy(dummy, "delayed", n)
    x = np.linspace(0, 100, n)
    ax.set_xticks([0, 25, 50, 75, 100], ["10 万", "15 万", "20 万", "25 万", "30 万"])
    for fn, title, color in (
        (line.original, "原余弦", "#18519e"),
        (line.rate, "线性", "#df652f"),
        (lambda i, n: delayed.rate(i + 1), "延迟余弦", "#0b8575"),
    ):
        ax.plot(x, [100 * fn(i, n) for i in range(n)], label=title, color=color, lw=2.4)
    for s, (tx, ty) in enumerate(schedules()):
        ax.plot(
            tx,
            ty,
            label="Plateau 三种子" if s == 0 else None,
            color="#8250b2",
            lw=1.5,
            alpha=0.75,
            linestyle=["-", "--", ":"][s],
        )
    second.set_xticks(
        [0, 25, 50, 75, 100], ["30 万", "35 万", "40 万", "45 万", "50 万"]
    )
    y = [100 * lr.rate("anneal", i, n) for i in range(n)]
    second.axhline(10, label="固定 10%", lw=2.2, color="#18519e", ls="--")
    second.plot(x, y, label="余弦 19% → 1%", color="#df652f", lw=2.6)
    second.plot([0, 0], [10, 19], ":", color="#df652f", lw=2.7, clip_on=False)
    for pos in (0, 25, 50, 75, 100):
        val = 10 + 9 * np.cos(np.pi * pos / 100)
        second.scatter(pos, val, color="#df652f", s=32, zorder=4, clip_on=False)
        second.annotate(
            f"{val:g}%" if pos % 50 == 0 else f"{val:.2f}%",
            (pos, val),
            xytext=(5 if pos < 100 else -4, 6),
            textcoords="offset points",
            ha="left" if pos < 100 else "right",
            color="#a9431c",
            fontsize=10,
        )
    for axis, cols in zip(axes, (4, 2)):
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.13),
            ncol=cols,
            frameon=False,
            fontsize=10,
            handlelength=1.8,
            columnspacing=1.3,
        )
    fig.text(0.063, 0.944, "学习率占原联合训练峰值的比例", color="#42546b")
    fig.text(
        0.985,
        0.944,
        "CNN 峰值 0.0001　·　注意力与 OD 读出峰值 0.0003",
        ha="right",
        color="#42546b",
    )
    fig.savefig(
        Path(__file__).resolve().parents[1] / "docs/figures/h60_lr.png", dpi=160
    )


if __name__ == "__main__":
    draw()
