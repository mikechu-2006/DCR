"""Plot recorded validation checkpoints, training losses and seed ensembles."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/cnn_p4_sv35/equiv/curves/analysis.json"
OUT = ROOT / "docs/figures/cnn_sv35_augmentation.png"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
BLUE, RED, TEAL, ORANGE, INK, LIGHT = "#285491", "#AD4D12", "#007C72", "#D99528", "#193045", "#53687D"
STYLES = [("M", "M 原版", BLUE, "o"), ("MA", "M 增强", TEAL, "o"),
          ("H60", "H60 原版", RED, "s"), ("HA", "H60 增强", ORANGE, "s")]


def panel(ax, name, subtitle, xticks, xlim, ylim):
    ax.text(0, 1.16, name, transform=ax.transAxes, fontsize=15, weight="bold", color=INK)
    ax.text(0, 1.045, subtitle, transform=ax.transAxes, fontsize=10.7, color=LIGHT)
    ax.set_xticks(xticks)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9E2EB", linewidth=.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=7, colors=LIGHT, labelsize=11)


def main():
    if FONT.exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})
    data = json.loads(DATA.read_text())
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(14, 9.2))
    fig.subplots_adjust(left=.083, right=.966, top=.789, bottom=.125, wspace=.22, hspace=.75)
    fig.text(.04, .936, "随机镜像与 0–19 ms 偏移对 M 和 H60 的影响", color=INK, weight="bold", fontsize=21)
    fig.text(.04, .89, "P4 / SV35   ·   三个配对种子   ·   NLL 越低越好", color=LIGHT, fontsize=12)
    labels = [Line2D([], [], label=label, lw=2.5, color=color, marker=m, markersize=7)
              for _, label, color, m in STYLES]
    fig.legend(handles=labels, loc="upper right", bbox_to_anchor=(.976, .928), ncol=4,
               frameon=False, columnspacing=1.35, fontsize=11.5, labelcolor=INK)
    panel(a, "01    原谱训练损失", "全库 492 万对，固定 β = 1   /   横轴为累计万对",
          [10, 30], (7, 33), (.507, .526))
    panel(b, "02    单模型验证损失", "全量 117,450 对，按谱面集五折校准   /   累计万对",
          [10, 30], (7, 33), (.503, .527))
    panel(c, "03    原 H60 追加 20 万对", "同一批新增比较，三种续训方式   /   单模型验证 NLL",
          [30, 35, 40, 45, 50], (29, 51), (.5047, .5100))
    panel(d, "04    30 万对终点的预测集成", "先平均分数再校准   /   横轴为成员数，两个成员取三种组合的均值",
          [1, 2, 3], (.87, 3.13), (.4986, .5108))
    c.set_xlabel("累计训练比较数（万对）", labelpad=6, color=LIGHT, fontsize=10.5)
    for name, _, color, marker in STYLES:
        style = dict(color=color, marker=marker, markersize=7, linewidth=2.2,
                     markeredgecolor="white", markeredgewidth=.8)
        a.plot([10, 30], [data["train"]["endpoints"][name][i]["train"] for i in ("10", "30")],
               linestyle=(0, (3, 3)), **style)
        b.plot([10, 30], [data["val"][name][i]["single"] for i in ("10", "30")],
               linestyle=(0, (3, 3)), **style)
        group = data["ensemble"]["MA-M" if name.startswith("M") else "HA-H60"]
        d.plot([1, 2, 3], group["sizes"][name]["raw_mean"], **style)
    for name, label, color, marker in [("fixed", "固定 10%", "#65798B", "^"),
                                       ("anneal", "19% 降至 1%", "#7056AE", "s"),
                                       ("restart", "重置 AdamW", "#007872", "o")]:
        values = [data["val"]["H60"]["30"]["single"]]
        values += [data["val"][name][str(i)]["single"] for i in (35, 40, 45, 50)]
        c.plot([30, 35, 40, 45, 50], values, color=color, label=label, lw=2.15, marker=marker,
               markersize=6.5, markeredgecolor="white", markeredgewidth=.7)
    c.legend(fontsize=10.3, frameon=False, labelcolor=INK, ncol=3, loc="upper left",
             borderaxespad=.05, columnspacing=1.25, handlelength=1.8)
    fig.text(.04, .029, "上排仅在 10 万、30 万对留有共同检查点。虚线只连接端点。H60 的 10 万对检查点是插入注意力前的 S。"
             "下排左图仅含原版。", fontsize=11.5, color=LIGHT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
