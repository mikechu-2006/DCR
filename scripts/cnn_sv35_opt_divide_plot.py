"""Distinguish splitting a fixed budget from adding equally trained models."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_p4_sv35/seeds/divide_summary"
OUTPUT = ROOT / "docs/figures/h60_split_budget.png"
INK = "#19314b"
HUES = {"fixed": "#bb5027", "sqrt": "#00726d"}


def draw(folder=RUN, output=OUTPUT, dpi=170):
    matplotlib.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "font.size": 11, "text.color": INK}
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.075, right=0.957, bottom=0.26, top=0.72, wspace=0.27)
    x = np.arange(4)
    ks = [1, 3, 9, 27]
    for ax, title, ticks in zip(
        axes,
        ["总量固定，拆分后每份训练缩短", "每份训练固定，使用更多已训练的成员"],
        [
            ["1 份", "3 份", "9 份", "27 份"],
            ["取 1 个", "取 3 个", "取 9 个", "取 27 个"],
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=13, color=INK, weight="bold", pad=14)
        ax.set_xticks(x, ticks)
        ax.tick_params(length=0, pad=7, labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce6eb", lw=0.9)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.25, 3.25)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=0.23)
    for rule, label in (("fixed", "原学习率"), ("sqrt", "学习率乘以 √K")):
        table = pd.read_csv(folder / rule / "summary.csv").set_index("k")
        sub = (
            pd.read_csv(folder / rule / "subsets.csv")
            .query("k == 27")
            .set_index("size")
        )
        np.testing.assert_allclose(table.loc[27, "oof_mean"], sub.loc[27, "oof_mean"])
        for ax, rows in zip(axes, (table, sub), strict=True):
            y = rows.loc[ks, "oof_mean"].to_numpy()
            ax.plot(
                x,
                y,
                color=HUES[rule],
                label=label,
                lw=2.4,
                marker="o" if rule == "sqrt" else "s",
                ms=8,
                mec="white",
            )
            for i, score in enumerate(y):
                if i == 0 and ax is axes[0] and rule == "sqrt":
                    continue
                above = rule == "fixed"
                ax.annotate(
                    f"{score:.4f}",
                    (i, score),
                    textcoords="offset points",
                    xytext=(0, 8 if above else -9),
                    ha="center",
                    va="bottom" if above else "top",
                    color=INK if i == 0 and ax is axes[0] else HUES[rule],
                    fontsize=10,
                )
    fig.text(0.035, 0.925, "H60 的训练预算应该分几份？", size=18, weight="bold")
    fig.text(
        0.035, 0.852, "P4 / SV35 全验证集  ·  先分别校准，再平均 logit  ·  NLL 越低越好"
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        ncol=2,
        bbox_to_anchor=(0.965, 0.981),
        frameon=False,
    )
    for ax, caption in zip(
        axes,
        ["总计 300,016 对，5,326 次更新", "从 K = 27 的模型中取子集，每份约 1.1 万对"],
        strict=True,
    ):
        ax.set_xlabel(caption, color="#364d66", labelpad=12)
    fig.text(
        0.035,
        0.045,
        "右图的纵轴单独缩放。取 3 或 9 个成员时各抽 100 组，取 1 或 27 个时列举全部组合。",
        color="#53687d",
        size=10,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    draw()
