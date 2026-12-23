"""Plot paired changes relative to M trained on player BT, per seed and on average."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "cnn_oracle_transfer.png"


def main():
    rows = pd.read_csv(
        ROOT / "runs/cnn_p4_sv35/oracle_cnn/summary_extended/details.csv"
    ).set_index(["model", "seed"])
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": "#172943",
            "xtick.color": "#475977",
            "ytick.color": "#172943",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 6.2), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.972, top=0.76, bottom=0.16, wspace=0.20)
    fig.text(
        0.035,
        0.92,
        "改用 Oracle 监督后，训练与验证损失如何变化？",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.035,
        0.86,
        "纯 CNN M    /    同阶段玩家 BT 为零点    /    左侧表示改善    /    单位为 0.001 NLL",
        color="#465972",
    )
    colors = {"soft": "#097967", "mse": "#bd531c"}
    groups = [(a, s) for a in ("mse", "soft") for s in ("warm", "continue", "joint")]
    yy = np.array([5.4, 4.4, 3.4, 2, 1, 0])
    for ax, metric, title in zip(
        axes, ("train", "oof"), ("全训练库  ·  固定 β = 1", "独立验证谱  ·  交叉校准")
    ):
        ax.set_title(title, loc="left", weight="bold", pad=10, fontsize=12)
        ax.axvline(0, color="#718096", lw=1.1, ls="--")
        ax.axhline(2.7, color="#e2e6ef", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.6, color="#e2e6ef")
        ax.set_ylim(-0.54, 6.02)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        rec = []
        for (arm, stage), y in zip(groups, yy, strict=True):
            reference = "bt_warm" if stage == "warm" else "bt_joint"
            x = (
                1000
                * (rows.loc[f"{arm}_{stage}", metric] - rows.loc[reference, metric])
                .sort_index()
                .to_numpy()
            )
            assert x.shape == (3,)
            rec.append(x)
            c = colors[arm]
            ax.plot([x.min(), x.max()], [y - 0.18, y - 0.18], c=c, lw=1.6, alpha=0.5)
            ax.scatter(
                x,
                np.full(3, y - 0.18),
                color=c,
                s=32,
                zorder=2,
                alpha=0.6,
                edgecolor="white",
                linewidth=0.75,
            )
            ax.scatter(
                [x.mean()],
                [y],
                marker="D",
                s=78,
                c=c,
                zorder=3,
                edgecolor="white",
                linewidth=1.0,
            )
            ax.annotate(
                f"{x.mean():+.2f}",
                (x.mean(), y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=c,
                weight="bold",
                fontsize=10,
            )
        lo = min(0, np.min(rec))
        hi = max(0, np.max(rec))
        pad = 0.11 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].set_yticks(
        yy,
        [
            "逐谱回归　10 万",
            "继续回归　15 万",
            "回归转 BT　15 万",
            "概率监督　10 万",
            "继续概率　15 万",
            "概率转 BT　15 万",
        ],
    )
    fig.text(
        0.035,
        0.053,
        "圆点为三个配对种子，菱形为均值。10 万对后，从同一检查点分别保留原监督或转回玩家 BT，各训练 5 万对。",
        color="#465972",
        fontsize=10,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
