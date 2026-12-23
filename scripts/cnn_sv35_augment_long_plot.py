"""Paired seed-0 learning-rate, validation and training curves up to 700k."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_augment_plot import FONT, INK, LIGHT, RED, ROOT, TEAL, font_manager, plt
from scripts.cnn_sv35_seed_tail import rate
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

RUN = ROOT / "runs/cnn_p4_sv35/equiv/long_cosine"
OUT = ROOT / "docs/figures/cnn_sv35_augment_long.png"


def schedules(n):
    def cycle(m):
        return np.array([rate("joint", "lower", i, m) for i in range(m)])

    return {"restart": np.tile(cycle(n), 2), "long": cycle(2*n)}


def main():
    data = json.loads((RUN / "summary.json").read_text())["points"]
    times = sorted(data["restart"], key=int)
    if len(times) != 25 or set(times) != set(data["long"]):
        raise ValueError("Requires all 25 paired observations")
    if any(row["provisional"] for arm in data.values() for row in arm.values()):
        raise ValueError("Unverified checkpoints")
    n = data["restart"]["50"]["step"]
    lr = schedules(n)
    steps = np.array([data["restart"][t]["global_step"] for t in times])
    x = np.array([data["restart"][t]["views"] for t in times]) / 10000
    # Use one observation per step for the rate panel. Interpolate the horizontal
    # coordinate between known cumulative pair counts, never loss or rate.
    xs = np.interp(np.arange(1, 2*n+1), steps-steps[0], x)
    if FONT.exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 9.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2, 1.45]})
    fig.subplots_adjust(left=.094, right=.955, top=.83, bottom=.127, hspace=.51)
    fig.text(.043, .94, "H60 随机增强  ·  一次长退火与两次短退火", fontsize=20, weight="bold", color=INK)
    fig.text(.043, .892, "同一 30 万对权重和训练批次     /     种子 0     /     P4 · SV35",
             fontsize=11, color=LIGHT)
    for arm, label, color, marker in (("restart", "两段各 20 万对", RED, "s"),
                                      ("long", "连续 40 万对", TEAL, "o")):
        rows = [data[arm][k] for k in times]
        axes[0].plot(xs, lr[arm], color=color, lw=2.1)
        for ax, values in zip(axes[1:], ([r["nll"] for r in rows],
                                         [r["train_probe"]["loss"] for r in rows]), strict=True):
            ax.plot(x, values, marker=marker, color=color, lw=2, ms=6, mec="white", mew=.8, label=label)
        print(arm, "sum of LR multipliers", round(lr[arm].sum(), 6), "first half fraction",
              round(lr[arm][:n].sum()/lr[arm].sum(), 6))
    for i, (ax, title) in enumerate(zip(axes, ("学习率  ·  相对于峰值的倍数",
                                             "验证 NLL  ·  117,450 对，按谱面集五折交叉校准",
                                             "固定训练样本 NLL  ·  前 256 批原谱，β = 1"), strict=True)):
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=10, color=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE3E9", lw=.75)
        ax.axvline(data["restart"]["50"]["views"]/10000, color=LIGHT, lw=1, ls=(0, (3, 4)), alpha=.75)
        if i == 0:
            ax.set_yticks([0, .5, 1])
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7 if i == 1 else 5, steps=[1, 2, 4, 5, 8, 10]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if i == 0 else "%.3f"))
        ax.set_xticks(range(30, 71, 5))
        ax.set_xlim(29.5, 70.5)
        ax.tick_params(length=0, pad=6, labelbottom=True, labelsize=10, colors=LIGHT)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel("累计训练比较数（万对）", fontsize=11, color=INK, labelpad=10)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(.966, .9), labelcolor=INK,
               ncol=2, frameon=False, fontsize=11.5, columnspacing=1.4)
    fig.text(.043, .023, "虚线处只有短周期组重置 AdamW 并再次预热。损失按记录加权，越低越好。"
             "两组均用无增强的原谱评估。", fontsize=10.5, color=LIGHT)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
