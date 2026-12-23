"""Draw the actual paired HA continuation points, never interpolating missing seeds."""
from pathlib import Path
import json
import sys

import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_augment_plot import ROOT, FONT, BLUE, RED, TEAL, INK, LIGHT

RUN = ROOT / "runs/cnn_p4_sv35/equiv"
OUT = ROOT / "docs/figures/cnn_sv35_augment_extension.png"
PURPLE = "#7C4D91"


def main():
    data = json.loads((RUN / "extension/summary.json").read_text())
    start = json.loads((RUN / "curves/analysis.json").read_text())["train"]["by_seed"]["HA"]["30"]
    models = data["models"]
    times = {arm: sorted(int(k.split("@")[1]) for k, v in models.items()
                         if k.startswith(arm + "@") and v["complete"])
             for arm in ("HA", "H60")}
    if FONT.exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})
    fig, panels = plt.subplots(2, 2, figsize=(14.8, 9.3), sharex=True)
    fig.subplots_adjust(left=.075, right=.966, top=.81, bottom=.14, wspace=.19, hspace=.49)
    fig.text(.035, .938, "H60 续训  ·  随机镜像与 0–19 ms 整谱偏移", color=INK, weight="bold", fontsize=21)
    fig.text(.035, .891, "P4 / SV35    全量比较按 record 加权    |    验证按谱面集五折校准    |    NLL 越低越好",
             color=LIGHT, fontsize=12)
    style = dict(lw=2.0, markersize=5.3, markeredgecolor="white", markeredgewidth=.6)
    for ax, key in zip(panels[0], ("single", "raw_mean"), strict=True):
        for arm, color, label, marker in (("H60", BLUE, "原版", "s"), ("HA", TEAL, "随机增强", "o")):
            vals = [models[f"{arm}@{t}"][key]["nll"] for t in times[arm]]
            ax.plot(times[arm], vals, color=color, label=label, marker=marker, **style)

    def training(t, seed):
        if t == 30:
            return start[seed]["first256"]
        return data["points"][f"HA@{t}"][seed]["train_probe"]["loss"]

    x = times["HA"]
    for i, color in enumerate([BLUE, TEAL, RED]):
        for ax, ys in zip(panels[1], (
            [models[f"HA@{t}"]["single"]["by_seed"][str(i)] for t in x],
            [training(t, str(i)) for t in x],
        ), strict=True):
            ax.plot(x, ys, color=color, label=f"种子 {i}", marker="o", **style)
    for ax, title in zip(panels.flat, ["单模型验证 NLL  ·  三种子均值", "三模型验证 NLL  ·  先平均分数再校准",
                                     "增强版验证 NLL  ·  逐种子", "增强版固定训练样本 NLL  ·  原谱，β = 1"], strict=True):
        ax.set_title(title, fontsize=14, color=INK, pad=15, loc="left", weight="bold")
        ax.set_axisbelow(True)
        ax.set_xticks(np.arange(30, max(x)+1, 5 if max(x) <= 70 else 10))
        ax.set_xlim(29, max(x)+1)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#DBE3E9", lw=.8)
        for t in range(50, max(x), 20):
            ax.axvline(t, color=PURPLE, ls=(0, (3, 4)), lw=1, alpha=.6)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, pad=6, labelbottom=True, colors=LIGHT, labelsize=10.5)
    for y, ax in [(.937, panels[0, 0]), (.891, panels[1, 0])]:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="center right", bbox_to_anchor=(.97, y),
                   frameon=False, ncol=3, columnspacing=1.5, fontsize=11.5, labelcolor=INK)
    fig.text(.51, .068, "累计训练比较数（万对）", ha="center", color=INK, fontsize=12)
    fig.text(.035, .022, "每 20 万对重置一次 AdamW。竖虚线标示阶段分界。原版仅有 30–50 万对对照。"
             "固定训练样本取各自原始训练计划的前 256 步。", color=LIGHT, fontsize=11)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
