"""Draw the fixed comparison list for the SV35 training-budget experiment."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_p4_sv35/seeds/opt_summary"
OUTPUT = ROOT / "docs/figures/h60_fixed_compute.png"
LABELS = {
    "base_ema": "指数移动平均 EMA",
    "base_swa": "末段权重均分 SWA",
    "flat_swa": "恒定末段学习率 + SWA",
    "zero_last": "联合阶段关闭衰减",
    "strong_last": "联合阶段衰减 0.3",
    "wide_last": "加宽到 128 通道",
}


def draw(folder=RUN, output=OUTPUT):
    table = pd.read_csv(folder / "primary.csv").set_index("model").loc[list(LABELS)]
    scores = pd.read_csv(folder / "summary.csv").set_index("model")
    ref = scores.loc["base_last"]
    colors = ["#056d68" if x < 0 else "#be5527" for x in table.delta]
    matplotlib.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "axes.unicode_minus": False,
            "text.color": "#19314b",
        }
    )
    fig, (ax, train) = plt.subplots(
        1, 2, figsize=(12.7, 5.8), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.subplots_adjust(left=0.208, right=0.965, wspace=0.19, bottom=0.24, top=0.74)
    y = np.arange(len(table))[::-1]
    for panel, key, title in (
        (ax, "oof", "验证集  ·  按谱面集交叉校准"),
        (train, "train", "全训练库  ·  β = 1"),
    ):
        panel.set_title(
            title, loc="left", fontsize=12, pad=12, fontweight="bold", color="#19314b"
        )
        panel.set_yticks(y, list(LABELS.values()) if panel is ax else [])
        panel.tick_params(length=0, pad=8, labelcolor="#19314b")
        panel.set_ylim(-0.55, 5.55)
        panel.spines[:].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="x", color="#e1e9ed", linewidth=1.0)
        panel.axvline(0, color="#617087", linewidth=1.2, zorder=1)
        panel.axhline(0.5, ls="--", color="#c1ced6", linewidth=1, zorder=0)
        mean = table.delta if panel is ax else table.train_delta
        if panel is ax:
            panel.hlines(
                y,
                table.account_lo * 1000,
                table.account_hi * 1000,
                color=colors,
                lw=2.4,
                zorder=2,
            )
        for s in range(3):
            panel.scatter(
                table[f"{key}_delta_{s}"] * 1000,
                y + (s - 1) * 0.105,
                color="#8797a5",
                s=25,
                alpha=0.85,
                zorder=3,
            )
        c = ["#056d68" if x < 0 else "#be5527" for x in mean]
        panel.scatter(
            mean * 1000,
            y,
            s=85,
            c=c,
            marker="D",
            edgecolor="white",
            linewidth=1,
            zorder=4,
        )
        panel.set_xlabel("ΔNLL × 1,000", color="#435971", labelpad=10)
        panel.margins(x=0.09)
    fig.text(
        0.035,
        0.93,
        "固定训练预算下，哪些改动能降低单模型损失？",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.855,
        f"相对 96 通道 H60 最后一步的差值，负值代表改善。基线验证 NLL {ref.oof:.6f}，训练 NLL {ref.train:.6f}。",
        fontsize=11,
    )
    legend = [
        Line2D(
            [], [], ls="", color="#38506a", marker="D", ms=7, label="三种子平均差值"
        ),
        Line2D([], [], ls="", color="#8797a5", marker="o", ms=5, label="各种子差值"),
        Line2D(
            [], [], color="#38506a", lw=2.4, label="验证集账号配对 95% 区间（固定模型）"
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=3,
        frameon=False,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
