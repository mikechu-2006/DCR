"""Matched changes on the two overlapping tests and out-of-fold validation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_augment_plot import FONT, INK, LIGHT, ROOT, TEAL, RED, font_manager, plt

ROWS = [
    ("A.sat-O.sat", "恢复高分训练   A − O"),
    ("A.sat-A.bt", "固定分数换饱和校准   A"),
    ("A.sat0-A.sat", "校准时去掉 L2   A"),
    ("B.sat-A.sat", "饱和训练   B − A"),
    ("R.sat-B.sat", "训练时去掉 L2   R − B"),
    ("C.sat-A.sat", "对称噪声训练   C − A"),
    ("U.sat-A.sat", "BT 训练加逐谱尺度   U − A"),
    ("U.sat-Ud.sat", "仅预测时启用 u   U − Ud"),
    ("V.sat-B.sat", "饱和训练加逐谱尺度   V − B"),
    ("V.sat-Vd.sat", "仅预测时启用 u   V − Vd"),
]


def main():
    folder = ROOT / "runs/cnn_p4_sv35_nocap"
    out = folder / "eval/OABCURV"
    val = json.loads((folder / "val_oof.json").read_text())
    test = json.loads((out / "heldout.json").read_text())
    path = out / "val_fit.json"
    if (test["val_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or val["hashes"] != json.loads(path.read_text())["calibration"]["new"]["full"]["files"]):
        raise ValueError("Stale validation scores or calibration")
    cols = [val["paired"]["ensemble"]["all"]]
    for group in ["new", "old"]:
        cols.append(test["tests"][group]["full"]["calibrated"]["new"]["ensemble"]["all"]["contrasts"])
    if FONT.exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.233, right=.965, top=.775, bottom=.18, wspace=.12)
    fig.text(.04, .918, "恢复高准度成绩后，各项改动如何影响 H60 的预测损失？",
             fontsize=19, weight="bold", color=INK)
    fig.text(.04, .855, "全量比较   ·   三网平均   ·   差值为新做法减参照（NLL × 1000）   ·   横线为账号配对 95% 区间",
             fontsize=11.8, color=LIGHT)
    for ax, col, title in zip(axes, cols, ["新验证集折外", "新测试集", "旧测试集"], strict=True):
        ax.set_title(title, color=INK, fontsize=13, weight="bold", pad=10)
        ax.axvline(0, color="#8699A8", lw=1.2)
        ax.set_ylim(-.55, len(ROWS)-.45)
        for i, (key, label) in enumerate(reversed(ROWS)):
            if i % 2:
                ax.axhspan(i-.5, i+.5, facecolor="#F3F6F8", zorder=-1)
            row = col[key]
            low, center, high = np.array([row["account95"][0], row["delta"], row["account95"][1]])*1000
            color = TEAL if high < 0 else RED if low > 0 else LIGHT
            ax.plot([low, high], [i, i], color=color, lw=2.2, solid_capstyle="round")
            ax.plot(center, i, "o", color=color, mec="white", mew=.9, ms=8)
        ax.tick_params(length=0, colors=LIGHT, pad=7, labelsize=10.5)
        ax.grid(axis="x", color="#D7DFE5", linewidth=.65)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(len(ROWS)), [label for _, label in reversed(ROWS)], color=INK)
    fig.text(.04, .081, "向左表示损失下降。除两项校准实验外，各组都用正则饱和校准。新旧测试共用新验证集拟合的参数。",
             color=LIGHT, fontsize=10.6)
    fig.text(.04, .035, "两套测试集共享谱面和部分记录。区间只反映固定模型、谱池、校准参数下抽取账号的变化。",
             color=LIGHT, fontsize=10.6)
    fig.savefig(ROOT / "docs/figures/cnn_sv35_nocap.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
