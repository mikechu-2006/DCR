"""Draw the 31 calibrated-logit combinations on each evaluation partition."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/cnn_p4_sv35/seedmerge"
INK = "#122F46"
MUTED = "#4A6275"
BLUE = "#006B82"
RED = "#C84319"
GRAY = "#9FB6C6"
PURPLE = "#644796"


def draw():
    frame = pd.read_csv(DATA / "curve/subsets.csv").query("method=='logit'")
    long = (
        pd.read_csv(DATA / "analysis/budget_results.csv")
        .query("method=='logit' and group=='long'")
        .set_index("split")
    )
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.85))
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.232, top=0.722, wspace=0.235)
    fig.text(
        0.042,
        0.92,
        "增加 H60 种子后，平均收益和现有组合的收益有多大？",
        weight="bold",
        size=17,
    )
    fig.text(
        0.042,
        0.864,
        "全量 record 加权 NLL 越低越好    /    每份模型独立校准后平均 logit    /    每个面板包含 31 种组合",
        color=MUTED,
    )
    labels = [
        Line2D([], [], lw=0, marker="o", ms=5, color=GRAY, label="各 30 万对组合"),
        Line2D([], [], lw=2, marker="o", ms=5, color=BLUE, label="同规模组合均值"),
        Line2D([], [], lw=0, marker="D", ms=6, color=RED, label="原三份 0、1、2"),
        Line2D(
            [], [], lw=0, marker="s", ms=6, color=PURPLE, label="原三份各续训至 50 万对"
        ),
    ]
    fig.legend(
        handles=labels,
        ncol=4,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.033, 0.808),
        columnspacing=2.0,
    )
    for ax, split, title in zip(
        axes, ("val", "test"), ("验证集", "测试集"), strict=True
    ):
        part = frame[frame.split == split]
        assert len(part) == 31
        avg = part.groupby("k").nll.mean()
        old = part.loc[part.members.eq("0+1+2"), "nll"].item()
        end = avg[5]
        extra = long.loc[split, "nll"]
        ax.set_xlim(0.6, 5.53)
        ax.set_ylim(0.4932, 0.5102)
        ax.set_xticks(range(1, 6))
        ax.set_yticks([0.494, 0.497, 0.500, 0.503, 0.506, 0.509])
        ax.set_title(title, loc="left", size=13, pad=6, weight="bold")
        ax.grid(axis="y", color="#DDE6EB", lw=0.8, zorder=-1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for k, sub in part[part.members.ne("0+1+2")].groupby("k"):
            dx = (np.arange(len(sub)) - (len(sub) - 1) / 2) * 0.035
            ax.scatter(
                k + dx,
                sub.nll,
                c=GRAY,
                s=26,
                zorder=3,
                edgecolors="white",
                linewidth=0.65,
            )
        ax.plot(
            avg.index,
            avg,
            color=BLUE,
            marker="o",
            ms=6,
            lw=2.2,
            mec="white",
            mew=0.6,
            zorder=4,
        )
        ax.scatter(
            3, old, s=62, c=RED, marker="D", zorder=6, edgecolors="white", linewidth=0.8
        )
        ax.scatter(
            3,
            extra,
            s=60,
            c=PURPLE,
            marker="s",
            zorder=6,
            edgecolors="white",
            linewidth=0.8,
        )
        for value, color, offset, location, dx in [
            (old, RED, (-21, -30 if split == "test" else 43), 3, "right"),
            (extra, PURPLE, (25, -19 if split == "val" else 5), 3, "left"),
            (end, BLUE, (0, 18), 5, "center"),
        ]:
            ax.annotate(
                f"{value:.6f}",
                (location, value),
                xytext=offset,
                textcoords="offset points",
                fontsize=10.5,
                weight="bold",
                ha=dx,
                color=color,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.9),
                bbox=dict(fc="white", ec="none", pad=0.6),
                zorder=7,
            )
        ax.set_xlabel("模型份数", labelpad=6)
    fig.text(0.044, 0.079, "原三份在十个三元组合中的 NLL 位次", weight="bold")
    fig.text(
        0.331, 0.079, "验证集第 6，测试集第 1。两张图的纵轴尺度相同。", color=MUTED
    )
    fig.text(
        0.044,
        0.031,
        "各规模的灰点仅代表这五个种子的子集，组合之间复用模型。紫色方块使用额外训练预算，未计入蓝线。",
        color=MUTED,
        fontsize=9.6,
    )
    out = ROOT / "docs/figures/h60_seedmerge.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
