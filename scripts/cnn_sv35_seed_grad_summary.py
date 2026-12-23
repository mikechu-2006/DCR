"""Full training gradient norms, sample noise estimates and noise/signal parity scales."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_fullgrad as f  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def ratio(noise, sq, groups):
    """Noise equals squared full gradient under IID averaging, prior to clipping."""
    if noise <= 0 or sq <= 0:
        raise ValueError("Require finite nonzero signal and noise")
    return groups * noise / sq


def analyze():
    rows = f.p4.load_records("train")
    sampled = []
    records = []
    reported = pd.read_csv(f.p4.RUN_DIR / "seeds/budget/train.csv")
    for s in range(3):
        for ng, k in f.sample.LAYOUTS:
            entry = read(f.OUT / f"{s}_{ng}x{k}.json")
            src = entry["source"]
            if (
                src["checkpoint"]
                != f.train.digest(f.base.OUTPUT / str(s) / "H60/final.pt")
                or src["script"] != f.train.digest(f.sample.__file__)
                or src["sampler"] != f.train.digest(f.sample.sampling.__file__)
                or src["plan"] != f.train.plan_digest(f.sample.layout(rows, s, ng, k))
            ):
                raise ValueError(f"Wrong gradient sample {s} {ng} {k}")
            for acc, stats in entry["stats"].items():
                sampled.append(dict(layout=f"{ng}x{k}", seed=s, acc=int(acc), **stats))
        entry = read(f.OUT / f"full_{s}.json")
        ref = read(f.OUT / f"{s}_4x6.json")
        if (
            entry["source"] != ref["source"]
            or entry["script"] != f.train.digest(f.__file__)
            or entry["parameters"] != 578274
            or entry["pairs"] != 4920549
        ):
            raise ValueError(f"Wrong gradient reference {s}")
        loss = reported.query(
            "model=='baseline' and sample=='full' and seed==@s"
        ).nll.item()
        np.testing.assert_allclose(loss, entry["nll"], rtol=0, atol=2e-5)
        norm = np.array(entry["l2"])
        dot = np.array(entry["dot"])
        full = entry["grad_norm"]
        v = np.array(entry["centered_sq"])
        assert norm.shape == (128,)
        np.testing.assert_allclose(norm**2 + full**2 - 2 * dot, v, atol=1e-5, rtol=3e-4)
        np.testing.assert_allclose(
            np.sqrt(np.mean(norm**2)), ref["stats"]["1"]["rms"], rtol=2e-3
        )
        u = ratio(v.mean(), full**2, 4)
        rng = np.random.default_rng(20261217)
        interval = np.quantile(
            v[rng.integers(0, 128, size=(5000, 128))].mean(1) * 4 / full**2,
            [0.025, 0.975],
        )
        records.append(
            dict(
                seed=s,
                nll=entry["nll"],
                full_l2=full,
                signal=full**2,
                mean_l2=norm.mean(),
                median_l2=np.median(norm),
                rms_l2=np.sqrt((norm**2).mean()),
                clip=(norm > 1).mean(),
                noise=v.mean(),
                unbiased=ref["stats"]["1"]["variance"],
                draws=u,
                draws_lo=interval[0],
                draws_hi=interval[1],
                negative_projection=(dot < 0).mean(),
                score_norm=entry["score_norm"],
            )
        )
    return pd.DataFrame(sampled), pd.DataFrame(records)


if __name__ == "__main__":
    batches, stats = analyze()
    batches.to_csv(f.OUT / "summary.csv", index=False)
    stats.to_csv(f.OUT / "norms.csv", index=False)
    print(stats.round(6).to_string(index=False))
    print("ratio of means in draws", ratio(stats.noise.mean(), stats.signal.mean(), 4))
    print(
        "layout and accumulation",
        batches.groupby(["layout", "acc"])[
            ["clip_rate", "median", "variance", "clipped_variance"]
        ]
        .mean()
        .round(4),
    )
