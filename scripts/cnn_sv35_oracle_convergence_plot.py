"""Paired seed 0 trajectories. Dashed validation line is a sensitivity check."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def draw(source, dest):
    df = pd.read_csv(source / "trajectory.csv")
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 10.5,
            "text.color": "#142e43",
            "xtick.color": "#476078",
            "ytick.color": "#476078",
        }
    )
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 8.15),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 0.48]},
    )
    fig.subplots_adjust(left=0.108, right=0.965, top=0.807, bottom=0.137, hspace=0.43)
    fig.text(
        0.044,
        0.944,
        "按训练损失调整学习率，模型在新谱上的表现如何？",
        weight="bold",
        fontsize=16.8,
    )
    fig.text(
        0.045,
        0.898,
        "纯 CNN M   /   种子 0   /   每 2 万对评估一次   /   NLL 越低越好",
        color="#466175",
    )
    palette = {"bt": "#245f9b", "soft": "#c64e2d"}
    handles = [
        Line2D([], [], lw=2, color=c, marker="o", ms=4.5, label=k)
        for k, c in zip(
            ("玩家 BT", "Oracle 概率监督 Soft"), palette.values(), strict=True
        )
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=palette["soft"],
            lw=1.7,
            ls="--",
            label="Soft 验证，排除涉及《Kai Dan》的比较",
        )
    )
    fig.legend(
        handles=handles,
        ncol=3,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.035, 0.86),
        fontsize=10,
    )
    for ax, name in zip(
        axes,
        [
            "全训练库 NLL · 真实玩家标签，β = 1",
            "验证 NLL · 谱面集交叉校准",
            "学习率相对峰值",
        ],
        strict=True,
    ):
        ax.set_title(name, loc="left", fontsize=11, weight="bold", pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e6ed", lw=0.8)
        for x in (30, 60):
            ax.axvline(x, color="#93a6ba", ls=(0, (3, 3)), lw=1, zorder=1)
    for arm, color in palette.items():
        part = df[df.arm == arm].sort_values("step")
        x = part.pairs.values / 1e4
        if arm == "soft":
            axes[1].plot(x, part.without_kai, color=color, ls="--", lw=1.4, alpha=0.75)
        for ax, field in zip(axes, ["train", "oof"]):
            ax.plot(x, part[field], color=color, lw=1.7, marker="o", ms=2.9)
            ax.scatter(
                x[-1], part[field].iloc[-1], color=color, s=46, ec="white", zorder=5
            )
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
            ax.margins(y=0.12)
        axes[2].step(x, part.next_rate, color=color, where="post", lw=1.9, alpha=0.9)
    axes[2].set_yscale("log")
    axes[2].set_yticks([0.01, 0.1, 1.0], labels=["1%", "10%", "100%"])
    axes[2].minorticks_off()
    axes[2].set_ylim(0.007, 1.45)
    xend = df.pairs.max() / 1e4
    axes[2].set_xlim(9, xend + 2)
    axes[2].set_xticks(
        sorted(set(range(10, int(xend) + 1, 20 if xend > 130 else 10)) | {30, 60})
    )
    axes[2].set_xlabel("累计比较数（万对）", labelpad=7)
    fig.text(
        0.043,
        0.024,
        "竖线标出 30 万对和 60 万对。底图显示各阶段目标学习率，省略开头 180 步预热。",
        fontsize=9.5,
        color="#466175",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, facecolor="white", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    partial = parser.parse_args().partial
    source = ROOT / "runs/cnn_p4_sv35/oracle_cnn/summary_adaptive"
    draw(
        source / "partial" if partial else source,
        source / "partial" / "trajectory.png"
        if partial
        else ROOT / "docs/figures/cnn_soft_convergence.png",
    )
