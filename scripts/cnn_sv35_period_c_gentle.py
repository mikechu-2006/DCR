"""Exact A995 C PMFs for period draws with up to six charts and no HH mask."""

from pathlib import Path
import csv
import json
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_period_c_oracle as cohort
from scripts import cnn_sv35_combo92_gap as gap
from scripts import cnn_sv35_oracle_pmf_plot as plot

STEM = plot.OUT / "cnn_sv35_a995_c_gentle"


def group_mean(n, i, j, r):
    # Given inclusion of edge (i,j), a different edge may share one or zero endpoints.
    k = min(n, 6)
    if k == n:
        return np.full(len(r), r.mean())
    degree = np.bincount(i, weights=r, minlength=n) + np.bincount(
        j, weights=r, minlength=n
    )
    one = degree[i] + degree[j] - 2 * r
    neither = r.sum() - one - r
    p = (k - 2) / (n - 2)
    return (r + p * one + p * (k - 3) / (n - 3) * neither) / (k * (k - 1) / 2)


def check():
    for n in range(2, 11):
        i, j = np.triu_indices(n, 1)
        r = np.linspace(0.25, 0.99, len(i)) ** 1.4
        total = np.zeros_like(r)
        count = np.zeros_like(r)
        for group in combinations(range(n), min(n, 6)):
            inside = np.isin(i, group) & np.isin(j, group)
            total[inside] += r[inside].mean()
            count[inside] += 1
        np.testing.assert_allclose(group_mean(n, i, j, r), total / count, rtol=1e-12)


def compute():
    rows, teacher = cohort.cohort()
    d = rows.beatmap_id.map(teacher).to_numpy()
    cuts = np.arange(1, 97) / 8
    sums = np.zeros((4, len(cuts) + 1))
    pairs = 0
    for idx in rows.groupby("player_id", sort=False).indices.values():
        n = len(idx)
        if n < 2:
            continue
        a, b = np.triu_indices(n, 1)
        g = abs(d[idx[a]] - d[idx[b]])
        r = gap.preference(g, "gentle")
        k = min(n, 6)
        m = k * (k - 1) // 2
        mean = group_mean(n, a, b, r)
        bins = np.searchsorted(cuts, g, side="right")
        pairs += len(a)
        for target, weight in zip(
            sums, [np.ones_like(g), r, np.full_like(g, m), m * mean], strict=True
        ):
            target += np.bincount(bins, weights=weight, minlength=len(cuts) + 1) * (
                2 / (n - 1)
            )
    assert pairs == 4272793
    pmf = sums / sums.sum(axis=1, keepdims=True)
    ref = json.loads((cohort.fit.ROOT / "a995_c.json").read_text())
    for p, k in zip(pmf[:2], ["base", "gentle"], strict=True):
        np.testing.assert_allclose(
            np.add.reduceat(p, [0, 4, 8, 24]), ref["policies"][k]["mass"]
        )
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0)
    print(
        "base/gentle loss, base/gentle occurrences",
        100 * np.add.reduceat(pmf, [0, 4, 8, 24], axis=1),
    )
    with STEM.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "gap_min_inclusive",
                "gap_max_exclusive",
                "base_mass",
                "gentle_mass",
                "base_appearance",
                "gentle_appearance",
            ]
        )
        writer.writerows(
            zip([0] + cuts.tolist(), cuts.tolist() + ["inf"], *pmf, strict=True)
        )
    return pmf


def draw(pmf):
    fig = plot.plt.figure(figsize=(13, 7.4), facecolor="white")
    ink, sub, accent = plot.INK, plot.SUB, plot.COLORS["gentle"]

    def label(x, y, s, sz=12, b=False, c=ink, align="left"):
        fig.text(x, y, s, ha=align, fontproperties=plot.font(sz, b), color=c)

    label(0.063, 0.913, "A995 · 方案 C   /   温和双端如何分配训练权重", 23, True)
    label(
        0.063,
        0.856,
        "按 HA50 绝对难度差每 0.25 分一档，最后一档合并 ≥8 分。每组最多六张谱。两图均按原版温和双端规则精确计算。",
        11.5,
        False,
        sub,
    )
    for col, (title, subt) in enumerate(
        [
            ("训练损失权重", "组内按温和双端偏好分配损失"),
            ("比较对出现频率", "每个进入训练的比较计一次"),
        ]
    ):
        x0 = 0.063 + col * 0.49
        label(x0, 0.773, title, 16, True)
        label(x0, 0.73, subt, 11, False, sub)
        ax = fig.add_axes([x0, 0.32, 0.406, 0.36])
        x = np.arange(33)
        base, gentle = 100 * np.add.reduceat(
            pmf[col * 2 : col * 2 + 2], np.arange(0, 65, 2), axis=1
        )
        ax.axvspan(31.5, 32.5, color="#f1f4f8", zorder=-2)
        ax.bar(x, base, 0.82, color="#bdcbd9", label="原始抽样")
        ax.plot(
            x,
            gentle,
            color=accent,
            lw=2.4,
            marker="o",
            ms=4.3,
            mec="white",
            mew=0.5,
            label="温和双端",
        )
        ax.set_xlim(-0.5, 32.5)
        ax.set_ylim(0, 16)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e8ef", linewidth=0.7)
        ax.set_xticks(x[::4], [*range(8), "8+"])
        ax.set_yticks(range(0, 17, 4), [str(i) + "%" for i in range(0, 17, 4)])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6, labelsize=11, colors=sub)
        ax.set_xlabel("分差区间下界", fontproperties=plot.font(10), color=sub)
        ax.legend(frameon=False, prop=plot.font(11), labelcolor=ink)
        b, g = 100 * np.add.reduceat(pmf[col * 2 : col * 2 + 2], [0, 4, 8, 24], axis=1)
        for j, t in enumerate(["< 0.5", "0.5 – 1", "1 – 3", "≥ 3"]):
            xx = x0 + 0.048 + j * 0.104
            label(xx, 0.191, t, 11, True, ink, "center")
            label(xx, 0.145, f"{b[j]:.2f}%", 12, False, sub, "center")
            label(xx, 0.098, f"{g[j]:.2f}%", 13, True, accent, "center")
    label(
        0.063,
        0.031,
        "训练集   /   90% < ACC ≤ 99.5%    ·    仅排除指数得分大于 120 的时段    ·    4,272,793 对    ·    各列灰色为原始抽样，橙色为温和双端",
        10.5,
        False,
        sub,
    )
    for suffix in [".pdf", ".png"]:
        fig.savefig(STEM.with_suffix(suffix), dpi=160)
    plot.plt.close(fig)


if __name__ == "__main__":
    check()
    draw(compute())
