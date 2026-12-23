"""Paired changes in NLL after resuming V, and where filtering's effect comes from."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_augment_plot import FONT, INK, LIGHT, ROOT, TEAL, RED, BLUE, font_manager, plt
from scripts.cnn_sv35_nocap_budget_eval import sha


def main():
    folder = ROOT / "runs/cnn_p4_sv35_nocap/budget/eval/O_V_N_L_F_P"
    val = folder / "val_fit.json"
    result = json.loads((folder / "heldout.json").read_text())
    if result["val_sha256"] != sha(val):
        raise ValueError("Unmatched calibration")
    rows = [json.loads(val.read_text())["modes"]["full"]["groups"]]
    rows += [result["tests"][k]["full"]["groups"] for k in ("new", "old")]
    if FONT.exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    fig.subplots_adjust(left=.146, right=.97, top=.72, bottom=.23, wspace=.34)
    fig.text(.035, .9, "续训改善了测试损失，筛选的收益主要来自原有比较",
             fontsize=18.5, weight="bold", color=INK)
    fig.text(.035, .825, "增强 H60   ·   种子 0   ·   正则饱和校准   ·   差值为左侧做法减参照，负值代表损失下降",
             fontsize=11.3, color=LIGHT)
    pairs = [("N", "V", "自然续训 − 起点"), ("L", "N", "只补旧 − 自然"),
             ("F", "N", "按水平删 − 自然"), ("P", "N", "匹配随机删 − 自然"), ("F", "P", "按水平删 − 随机删")]
    y = np.arange(len(pairs))[::-1]
    for i, (row, label, color) in enumerate(zip(rows, ["验证折外", "新测试", "旧测试"], [BLUE, TEAL, RED])):
        intervals = []
        for left, right, _ in pairs:
            source = row["all"]["contrasts"]
            key = f"{left}.sat-{right}.sat"
            if key in source:
                t = source[key]
                intervals.append((t["delta"], *t["account95"]))
            else:
                t = source[f"{right}.sat-{left}.sat"]
                intervals.append((-t["delta"], -t["account95"][1], -t["account95"][0]))
        c, lo, hi = np.array(intervals).T*1000
        yy = y+.21*(1-i)
        a.hlines(yy, lo, hi, color=color, lw=1.6)
        a.plot(c, yy, "o", ms=6.7, color=color, label=label, mec="white", mew=.6)
    a.set_yticks(y, [p[2] for p in pairs])
    a.set_ylim(-.55, 4.55)
    a.set_xlabel("全量 NLL 差值 × 1000", labelpad=8, color=INK)
    a.legend(loc="lower center", bbox_to_anchor=(.5, 1.), ncol=3, frameon=False, fontsize=10.5,
             handletextpad=.3, columnspacing=1.2)
    row = rows[1]
    contributions = []
    for k in ("old", "one_high", "two_high", "all"):
        contributions.append([row[k]["share"]*(row[k]["metrics"][arm+".sat"]-row[k]["metrics"]["N.sat"])
                              for arm in ("F", "P")])
    x = np.array(contributions)*1000
    np.testing.assert_allclose(x[:3].sum(axis=0), x[3], atol=1.e-10)
    y = np.arange(4)[::-1]
    for i, (label, color) in enumerate([("按水平删", TEAL), ("匹配随机删", LIGHT)]):
        pos = y+.18*(1-2*i)
        b.barh(pos, x[:, i], color=color, label=label, height=.28)
        for z, value in zip(pos, x[:, i]):
            b.text(value+np.sign(value)*.08, z, f"{value:+.2f}", fontsize=10,
                   ha="right" if value < 0 else "left", va="center", color=INK)
    b.set_xlim(-4.65, 1.55)
    b.set_yticks(y, ["两端均旧", "单端高分", "双端高分", "合计"])
    b.axhline(.5, color="#D5DFE6", lw=.8)
    b.set_xlabel("相对自然续训，对新测试 NLL 差值的贡献 × 1000", labelpad=8, color=INK)
    b.legend(loc="lower center", bbox_to_anchor=(.5, 1.), ncol=2, frameon=False, fontsize=10.5)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E0E6EC", lw=.7)
        ax.axvline(0, color="#758999", lw=1.)
        ax.tick_params(length=0, colors=LIGHT, pad=6, labelsize=10.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.035, .045, "左图横线为账号配对 95% 区间。右图按 99.5% 划分三组，贡献等于组内损失差乘该组权重。",
             color=LIGHT, fontsize=10.5)
    fig.savefig(ROOT/"docs/figures/cnn_sv35_nocap_budget.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
