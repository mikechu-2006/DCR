"""Make the per-chart paired comparison and native M retention figures."""

from pathlib import Path
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/cnn_p4/sv_extreme"
FIG = ROOT / "docs/figures"
INK = "#132E44"
SEA = "#007F75"
PALE = "#B2DCD5"
SLATE = "#48647A"
ORANGE = "#BB501C"
LINE = "#DDE6EC"
regular = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def caption(fig, x, y, label, size=11, color=INK, heavy=False, align="left"):
    fig.text(
        x,
        y,
        label,
        fontproperties=bold if heavy else regular,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
    )


def title(bid):
    text = (ROOT / f"data/osu_cache/{bid}.osu").read_text(encoding="utf-8-sig")
    name = next(s[6:] for s in text.splitlines() if s.startswith("Title:"))
    if bid in (1361218, 1361219):
        return f"Tenkai Rising  ·  {bid}"
    return name if len(name) <= 33 else name[:30] + "…"


def plain(ax):
    for border in ax.spines.values():
        border.set_visible(False)
    ax.tick_params(colors=SLATE, labelsize=10, length=0, pad=5)
    ax.grid(axis="x", color=LINE, lw=0.8, zorder=-1)
    ax.set_axisbelow(True)


def players():
    data = json.loads((OUT / "paired_sensitivity.json").read_text())["all"]
    f = pd.read_csv(OUT / "candidate_flags.csv", index_col="beatmap_id")
    rows = (
        pd.DataFrame(data["by_twin"])
        .set_index("sv")
        .join(f)
        .sort_values("big_active_rate", ascending=False)
    )
    assert (rows.crossing_p_holm < 0.05).all()
    fig = plt.figure(figsize=(12.6, 10.8), facecolor="white")
    caption(
        fig, 0.04, 0.951, "同一个人打同一套按键，变速版的准度低多少？", 21, heavy=True
    )
    caption(
        fig,
        0.04,
        0.905,
        "20 组同键谱  /  双方均无额外模组  /  每人每组取 30 天内相隔最近的一对成绩",
        12,
        SLATE,
    )
    caption(fig, 0.04, 0.859, "按有效变速频率排序", 11, heavy=True)
    caption(fig, 0.316, 0.859, "次 / 秒", 11, heavy=True, align="center")
    caption(fig, 0.375, 0.859, "恒速版减变速版的准度中位差（百分点）", 11, heavy=True)
    caption(fig, 0.794, 0.859, "人数", 11, heavy=True, align="center")
    caption(fig, 0.91, 0.859, "仅一版达 96.5%", 11, heavy=True, align="center")
    caption(fig, 0.91, 0.833, "恒速版  /  变速版", 10, SLATE, align="center")
    ax = fig.add_axes([0.375, 0.132, 0.373, 0.683])
    plain(ax)
    ax.set_xlim(0, 31.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, 31, 5))
    for pos, (bid, row) in enumerate(rows.iterrows()):
        y = 0.132 + 0.683 * (1 - (pos + 0.5) / len(rows))
        color = SEA if row.big_active_rate >= 4 else ORANGE
        if pos and pos == int((rows.big_active_rate >= 4).sum()):
            fig.add_artist(
                plt.Line2D(
                    [0.04, 0.963],
                    [y + 0.0171] * 2,
                    transform=fig.transFigure,
                    lw=0.85,
                    color=ORANGE,
                    alpha=0.6,
                    linestyle="--",
                )
            )
        caption(fig, 0.04, y, title(bid), 9.5)
        caption(
            fig, 0.316, y, f"{row.big_active_rate:.2f}", 10.5, color, align="center"
        )
        lo, hi = row.median_ci
        ax.plot(
            [lo, hi], [pos, pos], lw=3, color=color, alpha=0.35, solid_capstyle="round"
        )
        ax.scatter(
            [row.gap_median],
            [pos],
            s=37,
            color=color,
            edgecolors="white",
            lw=0.65,
            zorder=4,
        )
        ax.text(
            hi + 0.5,
            pos,
            f"{row.gap_median:.1f}",
            va="center",
            ha="left",
            fontsize=9,
            color=color,
        )
        caption(fig, 0.794, y, str(row.n), 10, SLATE, align="center")
        caption(fig, 0.899, y, str(row.only_flat), 10, INK, align="right")
        caption(fig, 0.91, y, "/", 10, SLATE, align="center")
        caption(fig, 0.921, y, str(row.only_sv), 10, INK)
    caption(
        fig,
        0.04,
        0.075,
        "圆点与线段表示配对准度差的中位数及逐谱 95% 区间。橙色三张谱每秒不足 4 次，仍有显著过线差异。",
        10.5,
        SLATE,
    )
    caption(
        fig,
        0.04,
        0.045,
        "共 1,342 对、1,094 人。玩家可以出现在多组中。限同时发行双版本的谱，成绩留存、练习与版本选择可能影响结果。",
        10.5,
        SLATE,
    )
    fig.savefig(FIG / "cnn_sv_paired.png", dpi=155, facecolor="white")
    plt.close(fig)


def frontier():
    df = pd.read_csv(OUT / "M_evidence.csv", index_col="rule")
    base = df.loc["none"]
    candidates = [
        ("none", "不筛选"),
        ("paired", "仅双版本过线检验"),
        ("choice", "仅恒速使用检验"),
        ("paired_or_choice", "两种检验取并集"),
        ("active_motion50_twin", "高频且强度 ≥ 0.5"),
        ("hybrid_motion50_twin", "高频且（强度 ≥ 0.5 或有支持）"),
        ("active_motion40_twin", "高频且强度 ≥ 0.4"),
        ("motion_only", "强度 ≥ 0.4"),
        ("motion_or_supported", "强度或（高频且有支持）"),
        ("hybrid_repeat50_twin", "重复变速加行为"),
        ("motion_or_repeat", "强度或高频重复变速"),
        ("motion_or_repeat_or_supported", "前项加行为支持"),
        ("active_4_twin", "每秒至少 4 次"),
    ]
    fig = plt.figure(figsize=(12.8, 7.65))
    caption(fig, 0.045, 0.933, "保留的比较越多，无 SV 模型还损失多少？", 20, heavy=True)
    caption(
        fig,
        0.045,
        0.865,
        "P4 验证集  /  M 独立训练 30 万次比较  /  三个配对种子的平均损失差",
        11.5,
        SLATE,
    )
    keys = [v[0] for v in candidates]
    ax = fig.add_axes([0.29, 0.176, 0.32, 0.593])
    ay = fig.add_axes([0.694, 0.176, 0.265, 0.593])
    caption(fig, 0.045, 0.802, "筛选方法", 11, heavy=True)
    caption(fig, 0.24, 0.802, "移出谱数", 11, heavy=True, align="center")
    caption(fig, 0.29, 0.802, "段位 ΔNLL  ·  无 SV 减有 SV", 11, heavy=True)
    caption(fig, 0.694, 0.802, "保留训练比较", 11, heavy=True)
    for a in (ax, ay):
        plain(a)
        a.set_ylim(len(keys) - 0.5, -0.5)
        a.set_yticks([])
    limit = max(0.07, df.delta.max()) * 1.25
    ax.set_xlim(min(-0.001, df.delta.min() - 0.002), limit)
    ax.axvline(0, lw=0.9, color=INK)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.02))
    ay.set_xlim(95.7, 101.22)
    ay.set_xticks([96, 97, 98, 99, 100], labels=["96%", "97%", "98%", "99%", "100%"])
    for i, (key, name) in enumerate(candidates):
        y = 0.176 + 0.593 * (1 - (i + 0.5) / len(keys))
        row = df.loc[key]
        color = SLATE if i < 4 else SEA
        caption(fig, 0.045, y, name, 10.8, color)
        caption(fig, 0.24, y, str(int(row.charts)), 10.8, color, align="center")
        ax.barh(i, row.delta, height=0.42, color=color)
        ax.text(
            max(0, row.delta) + 0.001,
            i,
            f"{row.delta:+.4f}",
            va="center",
            fontsize=10,
            color=INK,
        )
        rate = 100 * row.train_pairs / base.train_pairs
        ay.plot([95.7, rate], [i, i], lw=3, color=PALE if i >= 4 else LINE)
        ay.scatter(rate, i, s=35, color=color, zorder=4)
        ay.text(rate + 0.10, i, f"{rate:.2f}%", va="center", fontsize=10, color=INK)
    caption(
        fig,
        0.045,
        0.081,
        "下方九项都包含有直接过线证据的双版本变速谱。每个子集独立校准和重算权重，训练样本固定。",
        10.5,
        SLATE,
    )
    caption(
        fig,
        0.045,
        0.043,
        "ΔNLL 越接近零，表示在该子集上两个模型的平均损失越接近。不同子集内的比较对象会改变。",
        10.5,
        SLATE,
    )
    fig.savefig(FIG / "cnn_sv_exclusion.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--players-only", action="store_true")
    FIG.mkdir(exist_ok=True, parents=True)
    players()
    if not args.parse_args().players_only:
        frontier()
