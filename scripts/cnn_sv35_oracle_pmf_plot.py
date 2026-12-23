"""Plot the marginal distribution of HA50 gaps under pair and group proposals."""

import csv
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
PREFIX = "cnn_sv35_oracle_pmf"
NAMES = {"a995_c": "A995 · 方案 C", "a995": "A995", "combo92": "Combo92"}
LABELS = dict(
    base="原始抽样",
    gentle="温和双端",
    joint="联合 Fisher",
    difficulty="仅 d",
    scale="仅 u",
    mix25="联合 Fisher + 25% 原始",
    rms_z="Oracle 整组 RMS",
    rms_joint="按 Fisher 分档的整组 RMS",
)
COLORS = dict(
    base="#64748b",
    gentle="#ce541b",
    joint="#2364c6",
    difficulty="#8960b4",
    scale="#008574",
    mix25="#a75479",
    rms_z="#008574",
    rms_joint="#8960b4",
)
INK = "#122e45"
SUB = "#496176"


def font(size, bold=False):
    return FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        size=size,
    )


def source():
    return {
        key: json.loads(
            (
                ROOT / "runs/cnn_p4_sv35/oracle_sampling" / (key + "_pmf.json")
            ).read_text()
        )
        for key in NAMES
    }


def compress(p):
    return 100 * np.add.reduceat(p, np.arange(0, 65, 4))


def static(data):
    fig = plt.figure(figsize=(15, 8.4), facecolor="white")
    fig.text(
        0.056,
        0.922,
        NAMES[data["protocol"]] + "   |   不同抽样方案的分差概率分布",
        fontproperties=font(23, True),
        color=INK,
    )
    fig.text(
        0.056,
        0.869,
        "每个点表示该分差区间占全部比较的概率。按 HA50 原始难度差的绝对值分箱，每 0.5 分一档，最后一档合并所有 ≥8 分的比较。",
        fontproperties=font(12),
        color=SUB,
    )
    if data["protocol"] == "a995_c":
        fig.text(
            0.968,
            0.93,
            "90% < ACC ≤ 99.5%   /   仅删除 S5 > 120 的训练时段",
            ha="right",
            fontproperties=font(11, True),
            color=COLORS["gentle"],
        )
    keys = [
        ["base", "gentle", "joint", "difficulty", "scale"],
        ["base", "gentle", "joint", "rms_z"],
    ]
    for idx, (panel, names) in enumerate(zip(["pair", "appearance"], keys)):
        x0 = 0.056 + idx * 0.49
        ax = fig.add_axes([x0, 0.415, 0.423, 0.29])
        diff = fig.add_axes([x0, 0.163, 0.423, 0.155])
        title = ["逐对抽样的目标 PMF", "成组抽样中比较对的出现 PMF"][idx]
        fig.text(x0, 0.794, title, fontproperties=font(16, True), color=INK)
        fig.text(
            x0,
            0.755,
            [
                f"全量枚举  {data['n']:,} 对  ·  以 record 权重为基础",
                "每组至多 6 张谱  ·  3 次各 10 万组回放的平均值",
            ][idx],
            fontproperties=font(10.8),
            color=SUB,
        )
        vals = {k: compress(data[panel][k]) for k in names}
        x = np.arange(17)
        for chart in (ax, diff):
            chart.set_xlim(-0.55, 16.55)
            chart.spines[:].set_visible(False)
            chart.set_axisbelow(True)
            chart.grid(axis="y", color="#dbe4ea", lw=0.78)
            chart.tick_params(axis="both", length=0, pad=6, labelsize=9.6, colors=SUB)
            chart.set_xticks(x)
            chart.axvspan(15.5, 16.55, color="#edf2f6", zorder=-2)
        ax.set_xticklabels([])
        diff.set_xticklabels([f"{a / 2:g}" for a in range(16)] + ["8+"], fontsize=9)
        diff.set_xlabel("分差区间下界", fontproperties=font(10), color=SUB, labelpad=7)
        ax.set_ylim(0, 35)
        ax.set_yticks(np.arange(0, 36, 5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
        diff.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        diff.yaxis.set_major_formatter(
            FuncFormatter(lambda y, _: f"{y:+g}" if y else "0")
        )
        diff.axhline(0, color="#778c9c", lw=1)
        fig.text(
            x0,
            0.342,
            "相对原始抽样的变化（百分点）",
            fontproperties=font(10.6, True),
            color=SUB,
        )
        ax.bar(
            x, vals["base"], width=0.76, color="#cbd5e1", label=LABELS["base"], zorder=1
        )
        for k in names[1:]:
            style = dict(
                color=COLORS[k],
                zorder=5 if k == "gentle" else 3,
                lw=2.7
                if k == "gentle"
                else 2
                if k not in ("scale", "difficulty")
                else 1.55,
                ls="--" if k in ("scale", "difficulty") else "-",
                marker=dict(
                    joint="s", gentle="o", rms_z="D", difficulty="^", scale="v"
                )[k],
                ms=4.6,
                markeredgewidth=0.55,
                markeredgecolor="white",
            )
            ax.plot(x, vals[k], label=LABELS[k], **style)
            diff.plot(x, vals[k] - vals["base"], **style)
        h, names_legend = ax.get_legend_handles_labels()
        # Keep the legend inside the region above the tail.
        ax.legend(
            [h[-1]] + h[:-1],
            [names_legend[-1]] + names_legend[:-1],
            loc="upper right",
            ncol=2,
            frameon=False,
            prop=font(10.7),
            labelcolor=INK,
            borderaxespad=0,
            columnspacing=1.25,
            handlelength=2.1,
            handletextpad=0.6,
        )
        diff.margins(y=0.13)
    fig.text(
        0.056,
        0.035,
        "右图固定每组有效比较数的分布。Oracle 整组 RMS 按组内平均 |z| 分档，用其他玩家的梯度均方根分配抽样概率。两图各方案的概率均合计为 100%。",
        fontproperties=font(10.4),
        color=SUB,
    )
    return fig


def export(data):
    with (OUT / (PREFIX + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "sampling",
                "policy",
                "label",
                "gap_min_inclusive",
                "gap_max_exclusive",
                "pmf",
            ]
        )
        for name, item in data.items():
            for mode in ("pair", "appearance", "mass"):
                for k, p in item[mode].items():
                    np.testing.assert_allclose(np.sum(p), 1.0, atol=1e-12, rtol=0)
                    writer.writerows(
                        [NAMES[name], mode, k, LABELS[k], a, b, v]
                        for a, b, v in zip(
                            [0] + item["cuts"], item["cuts"] + ["inf"], p, strict=True
                        )
                    )


if __name__ == "__main__":
    data = source()
    export(data)
    with PdfPages(OUT / (PREFIX + ".pdf")) as pdf:
        for name, row in data.items():
            fig = static(row)
            fig.savefig(OUT / (PREFIX + "_" + name + ".png"), dpi=155)
            pdf.savefig(fig)
            plt.close(fig)
    html = Path(__file__).with_suffix(".html")
    if html.exists():
        (OUT / (PREFIX + ".html")).write_text(
            html.read_text().replace(
                "__VALUES__", json.dumps([data, LABELS, COLORS], ensure_ascii=False)
            )
        )
