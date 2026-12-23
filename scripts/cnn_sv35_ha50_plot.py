"""Show test probabilities and the signed additive gain from each fixed gap bin."""
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_augment_plot import FONT, INK, LIGHT, RED, ROOT, TEAL, font_manager, plt


def main():
    folder = ROOT / "runs/cnn_p4_sv35/equiv/readout/ha50_link"
    test = json.loads((folder / "heldout.json").read_text())["modes"]["full"]
    rows = test["bins"]
    gain = -np.array([r["contribution"] for r in rows])
    np.testing.assert_allclose(gain.sum(), -test["results"]["ensemble"]["delta"])
    weight = np.array([r["weight"] for r in rows])
    labels = [f"{r['left']:g}–{r['right']:g}" if r["right"] is not None else "≥6" for r in rows]
    if FONT.exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})
    fig, (p, g) = plt.subplots(2, 1, figsize=(11.5, 7.4), sharex=True,
                              gridspec_kw={"height_ratios": [1.65, 1]})
    fig.subplots_adjust(left=.1, right=.965, top=.78, bottom=.205, hspace=.16)
    fig.text(.05, .93, "降低大分差时的过度自信，带来大部分 NLL 改善", color=INK,
             fontsize=20, weight="bold")
    fig.text(.05, .874, "P4 / SV35 全量测试集    ·    增强 H60 三网平均分数    ·    788,061 对    ·    排序保持不变",
             color=LIGHT, fontsize=12)
    x = np.arange(len(rows))
    for key, label, color, marker, line in (("observed", "实际方向命中率", INK, "o", "-"),
                                            ("bt", "原 BT 预测", RED, "s", "--"),
                                            ("sat", "饱和公式预测", TEAL, "^", "-")):
        p.plot(x, [r[key] for r in rows], color=color, marker=marker, ls=line, label=label,
               ms=8, lw=2.3, mec="white")
    p.legend(loc="lower center", bbox_to_anchor=(.5, .99), ncol=3, frameon=False, fontsize=11)
    p.set_ylim(.51, 1.023)
    p.set_yticks([.55, .65, .75, .85, .95, 1.])
    p.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    p.set_ylabel("排序正确的概率", fontsize=11, color=INK)
    g.bar(x, gain*1000, color=np.where(gain > 0, TEAL, RED), width=.65)
    g.axhline(0, color=LIGHT, lw=.8)
    g.set_ylim(-.95, 5.3)
    g.set_yticks([0, 2, 4])
    for j, delta in enumerate(gain*1000):
        g.text(j, delta+(.14 if delta >= 0 else -.12), f"{delta:+.2f}",
               va="bottom" if delta >= 0 else "top", ha="center", fontsize=10,
               color=TEAL if delta >= 0 else RED)
    g.set_ylabel("对总体改善的贡献\n（NLL × 1000）", color=INK, fontsize=11)
    g.set_xticks(x, [f"{label}\n{w:.2%}" for label, w in zip(labels, weight, strict=True)])
    g.set_xlabel("原始绝对分差   /   该组的比较权重", color=INK, labelpad=8, fontsize=11)
    for ax in (p, g):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE5EB", lw=.8)
        ax.set_xlim(-.5, len(rows)-.5)
        ax.tick_params(length=0, labelsize=10, labelcolor=LIGHT, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.05, .04, "分组左闭右开，组宽不同。下图正值代表损失下降，所有分组的贡献相加等于总体改善。", fontsize=10.5,
             color=LIGHT)
    fig.savefig(ROOT / "docs/figures/cnn_sv35_ha50_test.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
