"""Reliability by absolute chart-score gap, using the same raw ensemble in both curves."""
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_augment_plot import FONT, INK, LIGHT, RED, ROOT, TEAL, font_manager, plt


def main():
    path = ROOT / "runs/cnn_p4_sv35/equiv/readout/saturation.json"
    data = json.loads(path.read_text())["HA"]["family"]["regularized"]["0.01"]
    bins = data["bins_ensemble"]
    assert sum(x["pairs"] for x in bins) == 117450
    if FONT.exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})
    fig, (ax, mass) = plt.subplots(2, 1, sharex=True, figsize=(11, 6.9),
                                  gridspec_kw={"height_ratios": [3.6, 1]})
    fig.subplots_adjust(left=.09, right=.97, top=.77, bottom=.19, hspace=.09)
    fig.text(.05, .92, "同一组谱面难度，分差对应多大把握？", weight="bold", color=INK, fontsize=19)
    fig.text(.05, .865, "增强 H60  ·  50 万对 × 3 种子，先平均分数    /    验证集 117,450 对    /    预测排序不变",
             color=LIGHT, fontsize=11)
    x = np.arange(len(bins))
    for name, label, color, marker in [("correct", "实际排序正确率", INK, "o"),
                                        ("bt", "原公式预测", RED, "s"),
                                        ("sat", "带正则的饱和公式预测", TEAL, "^")]:
        ax.plot(x, [r[name] for r in bins], color=color, lw=2.2, marker=marker, ms=7,
                mec="white", mew=.8, label=label, ls="--" if name=="bt" else "-")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .985), fontsize=10.5)
    ax.set_ylim(.51, 1.02)
    ax.set_yticks([.55, .65, .75, .85, .95, 1.])
    ax.set_ylabel("排序正确的概率", fontsize=11, color=INK)
    mass.bar(x, [r["mass"] for r in bins], width=.64, color="#9BBACE")
    mass.set_ylim(0, .29)
    mass.set_yticks([0, .1, .2])
    mass.set_ylabel("比较权重", fontsize=11, color=INK)
    mass.set_xlabel("两谱难度分数的绝对差", labelpad=8, fontsize=11, color=INK)
    labels = [f"{r['left']:g}–{r['right']:g}" if r["right"] is not None else "≥6" for r in bins]
    mass.set_xticks(x, labels)
    for panel in (ax, mass):
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#DEE6EC", lw=.8)
        panel.tick_params(length=0, pad=5, labelsize=10, colors=LIGHT)
        panel.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
        panel.set_xlim(-.52, len(x)-.48)
        for spine in panel.spines.values():
            spine.set_visible(False)
    fig.text(.05, .043, "按谱面集五折交叉校准，按记录加权。横轴为左闭右开的分组，组宽不同。最右组含 904 对，占总权重 1.15%。",
             fontsize=10, color=LIGHT)
    fig.savefig(ROOT / "docs/figures/cnn_sv35_du_calibration.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
