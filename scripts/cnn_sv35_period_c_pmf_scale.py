"""Descriptive projections of PMF changes, on train only. No sampler is modified."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_sampling_groups as gr
from scripts import cnn_sv35_oracle_pmf_plot as plot

ROOT = gr.sam.fit.ROOT
STEM = plot.OUT / "cnn_sv35_a995_c_pmf_scale"


def compare(x, y):
    k = x @ y / (x @ x)
    return dict(
        k=k,
        cosine=x @ y / np.linalg.norm(x) / np.linalg.norm(y),
        residual=np.linalg.norm(y - k * x) / np.linalg.norm(y),
        max_err_3pp=100 * abs(y - 3 * x).max(),
        aligned=int((x * y > 0).sum()),
    )


def collapse(x, w=4):
    return np.add.reduceat(x, np.arange(0, 65, w))


def replay():
    ref = json.loads((ROOT / "a995_c_groups.json").read_text())
    edges, rows, table, ha = gr.sam.fetch("a995_c")
    del edges
    policy = {
        tuple(map(int, k.split("/"))): (np.array(v["split"]), np.array(v["rms"]))
        for k, v in ref["policies"]["z"].items()
    }
    out = []
    for rec in ref["replays"]:
        sample = gr.sam.groups(rows, rec["seed"], ref["draws"])
        _, tab = gr.describe(sample, table, ha, np.asarray(ref["moments"]))
        a, b, _, _, grp, _, _ = sample
        bins = np.minimum((abs(ha[b] - ha[a]) * 2).astype(int), 16)

        def freq(r):
            v = np.bincount(bins, weights=r[grp], minlength=17)
            return v / v.sum()

        o = gr.tilt(tab, policy, "z")
        g = gr.tilt(tab, None, "gentle")
        orig = tab["gentle"] / tab["gentle"].mean()
        p = freq(np.ones_like(g))
        for k, v in [("base", p), ("gentle", freq(g)), ("rms_z", freq(o))]:
            np.testing.assert_allclose(
                np.add.reduceat(v, [0, 1, 2, 6]), rec["schemes"][k]["appearance"]
            )
        x = freq(o) - p
        out.append(
            dict(
                seed=rec["seed"],
                matched=compare(x, freq(g) - p),
                original=compare(x, freq(orig) - p),
                group=compare((o - 1) / len(o), (g - 1) / len(g)),
                negative_at_three=float((1 + 3 * (o - 1) < 0).mean()),
            )
        )
        print(out[-1], flush=True)
    return out


def main():
    p = json.loads((ROOT / "a995_c_pmf.json").read_text())
    data = p["appearance"]
    raw = np.loadtxt(plot.OUT / "cnn_sv35_a995_c_gentle.csv", delimiter=",", skiprows=1)
    b, g = raw[:, 4:6].T
    x = np.subtract(data["rms_z"], data["base"])
    y = np.subtract(data["gentle"], data["base"])
    metrics = {}
    for width in [1, 2, 4, 8]:
        metrics[width / 8] = {
            k: compare(collapse(x, width), collapse(t, width))
            for k, t in [("matched", y), ("original", g - b)]
        }
    fig, ax = plot.plt.subplots(figsize=(11, 5.7))
    fig.subplots_adjust(left=0.092, right=0.972, bottom=0.235, top=0.756)
    label = plot.font
    fig.text(
        0.055,
        0.891,
        "方案 C   |   温和双端将分差分布的变化放大了约三倍",
        fontproperties=label(19, True),
        color=plot.INK,
    )
    fig.text(
        0.055,
        0.822,
        "对照相同候选组，固定每组有效对数分布。纵轴为相对原始抽样的出现概率变化，单位为百分点。",
        fontproperties=label(11),
        color=plot.SUB,
    )
    ax.grid(axis="y", color="#e1e7ed")
    ax.spines[:].set_visible(False)
    ax.axhline(0, lw=0.9, color=plot.SUB)
    for d, col, title, ls in [
        (x, "#8092a3", "Oracle 整组 RMS", "-"),
        (3 * x, "#2264bf", "Oracle 变化量 × 3", "--"),
        (y, "#c74b16", "温和双端形状", "-"),
    ]:
        ax.plot(
            100 * collapse(d),
            ls=ls,
            marker="o",
            mec="white",
            mew=0.7,
            lw=2.2,
            ms=6,
            label=title,
            color=col,
        )
    ax.set_xticks(range(17), [f"{i / 2:g}" for i in range(16)] + ["8+"])
    ax.tick_params(length=0, pad=6, colors=plot.SUB)
    ax.set_xlabel(
        "HA50 绝对分差下界，每档 0.5 分",
        fontproperties=label(11),
        labelpad=6,
        color=plot.SUB,
    )
    ax.legend(prop=label(11), frameon=False, loc="upper right")
    fig.text(
        0.055,
        0.046,
        "按分差汇总的描述性拟合。曲线不表示每个候选组的抽中概率，也不表示组内损失权重。末档为所有 ≥8 分的比较。",
        fontproperties=label(10),
        color=plot.SUB,
    )
    fig.savefig(STEM.with_suffix(".png"), dpi=160)
    fig.savefig(STEM.with_suffix(".pdf"))
    plot.plt.close(fig)
    result = dict(widths=metrics, replays=replay())
    (ROOT / "a995_c_pmf_scale.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
