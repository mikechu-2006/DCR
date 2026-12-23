"""Visualize paired budgets and the two levels of logit pooling."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "runs/cnn_p4_sv35/seeds/nine_summary"
OUTPUT = ROOT / "docs/figures/h60_nine.png"
INK = "#16314d"
COLORS = {"long": "#00756c", "sqrt": "#bd5024"}


def draw(folder=FOLDER, output=OUTPUT, dpi=170):
    main = pd.read_csv(folder / "summary.csv").set_index("model")
    parts = pd.read_csv(folder / "parents.csv")
    matplotlib.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "font.size": 11, "text.color": INK}
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.082, right=0.966, bottom=0.235, top=0.69, wspace=0.26)
    for ax, title, ticks in (
        (a, "训练总量增加时，两种方案的表现", ["30 万对", "60 万对", "90 万对"]),
        (
            b,
            "90 万对预算下，分两步观察平均预测的收益",
            ["单模型均值", "每 30 万对内合并", "全部合并"],
        ),
    ):
        ax.set_title(title, loc="left", fontsize=13, pad=14, color=INK, weight="bold")
        ax.set_xticks(range(3), ticks)
        ax.set_xlim(-0.34, 2.34)
        ax.tick_params(length=0, labelcolor=INK, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe6ec")
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    for key, label in (("long", "每份 30 万对"), ("sqrt", "每份 10 万对，学习率 × √3")):
        row = main.loc[key]
        color = COLORS[key]
        marker = "o" if key == "long" else "s"
        style = dict(color=color, marker=marker, label=label, ms=9, mec="white", lw=2.5)
        subset = parts[parts.model == key]
        means = []
        for count in (1, 2):
            scores = subset[subset.n_parents == count].oof_mean
            means.append(scores.mean())
            a.scatter(
                np.full(len(scores), count - 1 + (-0.065 if key == "long" else 0.065)),
                scores,
                s=30,
                alpha=0.55,
                c=color,
                marker=marker,
                lw=0,
            )
        means.append(row.oof_mean)
        a.plot(range(3), means, **style)
        levels = [row.oof, row.parent_mean, row.oof_mean]
        np.testing.assert_allclose(means[0], levels[1])
        b.plot(range(3), levels, **style)
        for ax, ys in ((a, means), (b, levels)):
            for i, y in enumerate(ys):
                above = key == "sqrt"
                offset = 11 if above else -11
                if ax is a and i < 2:
                    continue
                ax.annotate(
                    f"{y:.6f}",
                    (i, y),
                    xytext=(0, offset),
                    textcoords="offset points",
                    color=color,
                    va="bottom" if above else "top",
                    ha="center",
                )
    a.set_ylim(0.4982, 0.508)
    b.set_ylim(0.4982, 0.5138)
    fig.text(0.035, 0.92, "H60  ·  三份长训练与九份短训练", fontsize=18, weight="bold")
    fig.text(
        0.035,
        0.834,
        "P4 / SV35 全验证集  ·  每个成员交叉校准后平均 logit  ·  NLL 越低越好",
    )
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.975, 0.977),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.035,
        0.054,
        "左图小点为不同训练计划组合，实线连接各预算的均值。右图使用不同纵轴，三个位置均来自同一批已训练的模型。",
        color="#435971",
        fontsize=10,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    draw()
