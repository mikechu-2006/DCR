"""Measure realized HA50 exposure and effective loss from the twelve frozen plans."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_period_c as clean
from scripts import cnn_sv35_lambda_train as run, cnn_sv35_lambda_plan as plan
from scripts import cnn_sv35_oracle_pmf_plot as plot

STEM = plot.OUT / "cnn_sv35_lambda30"
NAMES = {
    "Base": "普通抽样",
    "L1": "Oracle λ=1",
    "L3": "Oracle λ=3",
    "Gentle": "温和双端",
}
COLORS = {"L1": "#008574", "L3": "#2364c6", "Gentle": "#ce541b"}


def measure():
    scores = plan.base.reference()[0]
    records = []
    chart_frames = plan.base.p4.ChartCache().frames
    for seed in range(3):
        anchor = clean.training_plan(seed)
        for arm in NAMES:
            if arm == "Base":
                draws = anchor
            else:
                ref, draws = run.checked_plan(arm, seed)
            freq = np.zeros(17)
            mass = np.zeros(17)
            frames = replayed = padded = forward = backwards = 0
            limit = run.job.rf.MAX_FRAMES
            for row, (ids, i, j, y, w) in zip(anchor, draws, strict=True):
                assert len(y) == len(row[3])
                frames += sum(chart_frames[t] for t in ids)
                blocks = [
                    (len(g), max(chart_frames[t] for t in g))
                    for g in run.train.groups(ids, chart_frames, limit)
                ]
                replay = int(sum(n * f for n, f in blocks) > 1.5 * limit)
                tokens = sum(n * ((f + 19) // 20) * 20 for n, f in blocks)
                padded += tokens
                replayed += replay
                forward += tokens * (1 + replay)
                backwards += len(ids)
                d = np.array([scores.at[t] for t in ids])
                bins = np.minimum((abs(d[i] - d[j]) * 2).astype(int), 16)
                mass += np.bincount(bins, weights=w, minlength=17)
                freq += np.bincount(bins, minlength=17)
            print(
                arm,
                seed,
                len(draws),
                int(freq.sum()),
                sum(len(r[0]) for r in draws),
                frames,
                flush=True,
            )
            for label, arr in (("appearance", freq), ("mass", mass)):
                p = arr / arr.sum()
                if arm != "Base":
                    np.testing.assert_allclose(
                        np.add.reduceat(p, [0, 1, 2, 6]), ref[label]
                    )
                records.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        measure=label,
                        frames=frames,
                        steps=len(draws),
                        comparisons=int(freq.sum()),
                        backward_charts=backwards,
                        replay_steps=replayed,
                        padded_backward=padded,
                        padded_forward=forward,
                        **{f"g{j / 2:g}": v for j, v in enumerate(p)},
                    )
                )
    return pd.DataFrame(records)


def draw(data):
    fig, axes = plot.plt.subplots(1, 2, figsize=(12, 4.65), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.245, top=0.72, wspace=0.09)
    fig.text(
        0.065,
        0.89,
        "分差分布相对普通抽样的变化",
        fontproperties=plot.font(17, True),
        color=plot.INK,
    )
    fig.text(
        0.065,
        0.815,
        "A995 / SV35 · 清洗 C    |    三个种子等权平均    |    纵轴为占比差（百分点）",
        fontproperties=plot.font(10),
        color=plot.SUB,
    )
    for ax, k, title in zip(
        axes, ("appearance", "mass"), ("实际出现次数", "实际损失权重"), strict=True
    ):
        p = (
            data.loc[data.measure == k]
            .groupby("arm")
            .mean(numeric_only=True)
            .filter(regex="^g")
        )
        for arm in NAMES:
            print(
                k,
                arm,
                np.round(100 * np.add.reduceat(p.loc[arm].values, [0, 1, 2, 6]), 4),
            )
        for arm, color in COLORS.items():
            ax.plot(
                range(17),
                100 * (p.loc[arm] - p.loc["Base"]).values,
                color=color,
                lw=2,
                marker="o",
                ms=4.8,
                mec="white",
                mew=0.6,
                label=NAMES[arm],
            )
        ax.set_title(
            title, loc="left", fontproperties=plot.font(12, True), color=plot.INK
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=plot.SUB, length=0)
        ax.grid(axis="y", color="#e0e7ed")
        ax.axhline(0, color="#8396a7", lw=1)
        ax.set_xticks(range(0, 17, 2), [*map(str, range(8)), "8+"])
    axes[1].legend(frameon=False, prop=plot.font(10), loc="upper right")
    fig.text(
        0.065,
        0.09,
        "横轴为 HA50 原始难度绝对差。每档宽 0.5 分，按左端点标记。最后一档合并 ≥8 分。",
        fontproperties=plot.font(10),
        color=plot.SUB,
    )
    fig.savefig(STEM.with_suffix(".png"), dpi=160)
    plot.plt.close(fig)


if __name__ == "__main__":
    frame = measure()
    frame.to_csv(STEM.with_suffix(".csv"), index=False)
    draw(frame)
