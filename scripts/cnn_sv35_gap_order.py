"""Measure historical gaps and dry-run order-only curricula on locked Oracle L1 draws."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_period_c as clean
from scripts import cnn_sv35_factor_train as factor, cnn_sv35_lambda_train as lam
from scripts import cnn_sv35_period_plan as period

ROOT = period.p4.RUN_DIR
STAGES = ("S", "H", "U")


def history(path, seed):
    directory = path / "plans"
    ref = json.loads((directory / "plans.json").read_text())["plans"][str(seed)]
    file = directory / f"{seed}.npz"
    assert period.train.digest(file) == ref["sha256"]
    draws = period.archive.unpack(file)
    assert period.train.plan_digest(draws) == ref["digest"]
    for folder in (f"B/{seed}/warm", f"B/{seed}/joint", f"V/{seed}"):
        assert (
            json.loads((path / folder / "config.json").read_text())["schedule"]
            == ref["digest"]
        )
    return np.split(np.arange(len(draws)), ref["steps"][:-1]), draws


def oracle(seed):
    prefix, draws = lam.checked_plan("L1", seed)
    _, ref, extension = factor.checked_plan("D", seed)
    assert ref["parent"]["digest"] == prefix["digest"]
    paths = [ROOT / f"lambda30/L1/A/{seed}/{name}" for name in ("warm", "joint")]
    paths.append(factor.folder("D", seed, "bt"))
    seconds = []
    previous = None
    for folder, schedule in zip(paths, (prefix, prefix, ref), strict=True):
        r = json.loads((folder / "result.json").read_text())
        cfg = r["config"]
        assert cfg["schedule"] == schedule["digest"] and cfg["objective"] == "bt"
        assert (
            cfg["train_rows"] == clean.manifest()["train"]
            and cfg["sampling_arm"] == "L1"
        )
        assert cfg["ln_half"] and cfg["sigma_ms"] == 0 and cfg["scale"] == 0.4
        if previous is not None:
            assert cfg["parent"] == previous
        previous = r["files"]["final.pt"]
        seconds.append(r["seconds"])
    warm, end = prefix["steps"]
    return (draws[:warm], draws[warm:end], extension), seconds


def gaps(draws, scores):
    ids, a, b, _, w = zip(*draws, strict=True)
    offsets = np.cumsum([0] + list(map(len, ids))[:-1])
    d = scores.loc[np.concatenate(ids)].to_numpy()
    assert np.isfinite(d).all()
    n = np.array(list(map(len, w)))
    offset = np.repeat(offsets, n)
    g = abs(d[offset + np.concatenate(a)] - d[offset + np.concatenate(b)])
    weight = np.concatenate(w).astype(float)
    starts = np.cumsum(n) - n
    total = np.add.reduceat(weight, starts)
    np.testing.assert_allclose(total, 1.0, atol=1e-6)
    # Each group has 1, 3, 6, 10 or 15 pairs and one quarter of the batch mass.
    # Denominator 120 represents all such fractions exactly.
    units = np.rint(weight * 120).astype(int)
    np.testing.assert_allclose(weight, units / 120)
    mass = np.column_stack(
        [np.add.reduceat(units * mask, starts) for mask in ((g >= 2) & (g < 3), g >= 3)]
    )
    return n, mass, g, weight


def summary(draws, scores):
    n, _, g, w = gaps(draws, scores)
    rank = np.argsort(g)
    q = g[rank[np.searchsorted(w[rank].cumsum(), w.sum() * np.array([0.5, 0.9]))]]
    return dict(
        pairs=n.sum(),
        avg=np.average(g, weights=w),
        median=q[0],
        p90=q[1],
        freq_ge3=100 * (g >= 3).mean(),
        **{
            k: 100 * np.average(mask, weights=w)
            for k, mask in dict(
                lt1=g < 1, mid=(g >= 2) & (g < 3), ge3=g >= 3, ge6=g >= 6
            ).items()
        },
    )


def permutation(n, mass, q, target, increase=0.02):
    """Return source indices. Move whole batches and their original augmentation keys."""
    pools = defaultdict(lambda: ([], []))
    for i in range(2 * q):
        pools[n[i], mass[i, 1 - target]][i // q].append(i)
    candidates = []
    for first, second in pools.values():
        first.sort(key=lambda i: mass[i, target])
        second.sort(key=lambda i: mass[i, target], reverse=True)
        for i, j in zip(first, second):
            gain = mass[j, target] - mass[i, target]
            if gain > 0:
                candidates.append((i, j, gain))
    # Spread swaps across the windows. Never sort consecutive updates by difficulty.
    order = np.arange(len(n))
    remaining = round(120 * q * increase)
    for t in np.random.default_rng(20261221).permutation(len(candidates)):
        i, j, gain = candidates[t]
        if gain <= remaining:
            order[i], order[j] = j, i
            remaining -= gain
    assert remaining <= 2, "Not enough eligible swaps for the planned dose"
    np.testing.assert_array_equal(np.sort(order[: 2 * q]), np.arange(2 * q))
    np.testing.assert_array_equal(order[2 * q :], np.arange(2 * q, len(n)))
    np.testing.assert_array_equal(n[order], n)
    np.testing.assert_array_equal(mass[order, 1 - target], mass[:, 1 - target])
    return order


def main():
    scores, hashes = period.reference()
    assert hashes == clean.manifest()["ha50"]
    rows, changes, timings = [], [], []
    for seed in range(3):
        for name, path in (("A995", ROOT / "old90"), ("nocap", period.archive.ROOT)):
            indices, draws = history(path, seed)
            for stage, ix in zip(
                (*STAGES, "50"), [*indices, np.arange(len(draws))], strict=True
            ):
                rows.append(
                    dict(
                        seed=seed,
                        data=name,
                        stage=stage,
                        **summary(draws[ix[0] : ix[-1] + 1], scores),
                    )
                )
        phases, seconds = oracle(seed)
        timings.append(seconds)
        q = len(phases[0]) // 4
        for stage, draws in zip(STAGES, phases, strict=True):
            rows.append(
                dict(seed=seed, data="C+L1", stage=stage, **summary(draws, scores))
            )
            if stage != "S":
                continue
            n, mass, _, _ = gaps(draws, scores)
            for target, name in enumerate(("23", "3+")):
                order = permutation(n, mass, q, target)
                for k in range(2):
                    ix = np.arange(k * q, (k + 1) * q)
                    changes.append(
                        dict(
                            seed=seed,
                            stage=stage,
                            band=name,
                            window=k + 1,
                            steps=q,
                            pairs=n[ix].sum(),
                            swaps=np.sum(order[ix] != ix),
                            before=mass[ix, target].mean() / 1.2,
                            after=mass[order[ix], target].mean() / 1.2,
                        )
                    )
    raw = pd.DataFrame(rows)
    print(
        raw.groupby(["stage", "data"]).mean().drop(columns="seed").round(4).to_string()
    )
    print(raw[raw.stage == "50"].round(4).to_string(index=False))
    print(
        pd.DataFrame(changes)
        .groupby(["stage", "band", "window"])
        .mean()
        .drop(columns="seed")
        .round(4)
        .to_string()
    )
    print("3 seeds, historical GPU hours by stage", np.sum(timings, axis=0) / 3600)


if __name__ == "__main__":
    main()
