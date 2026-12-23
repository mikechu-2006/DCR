"""Train-only sensitivity of gap preferences on Combo92, with grouped draw replay."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_combo92_data as data  # noqa: E402

ARMS = ("base", "far", "gentle", "both")
CUTS = np.array([0.5, 1, 2, 3, 4, 6])
OUT = data.ROOT / "gap_preview.json"


def preference(g, arm):
    if arm == "base":
        return np.ones_like(g, dtype=float)
    far = 0.25 + 0.75 / (1 + (g / 3) ** 4)
    if arm == "far":
        return far
    if arm == "gentle":
        return np.maximum(0.25, far * (1 - 0.3 * np.exp(-((g / 0.5) ** 2))))
    if arm == "both":
        return np.maximum(0.25, far * (1 - 0.6 * np.exp(-((g / 0.75) ** 2))))
    raise ValueError(arm)


def train_scores():
    info = json.loads(data.MANIFEST.read_text())["coverage"]["train"]
    parts = []
    for seed, h in enumerate(info["ha50"]):
        path = data.p4.RUN_DIR / "equiv/extension/50" / str(seed) / "train_scores.csv"
        assert data.train.digest(path) == h
        parts.append(
            pd.read_csv(path, float_precision="round_trip")
            .set_index("beatmap_id", verify_integrity=True)
            .score
        )
    return pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def exact(rows, e, scores):
    assert rows.split.eq("train").all()
    d = rows.beatmap_id.map(scores).to_numpy()
    assert np.isfinite(d).all()
    acc = -np.expm1(rows.loss.to_numpy(float))
    i, j = e.ia.to_numpy(), e.ib.to_numpy()
    signed = d[j] - d[i]
    g = abs(signed)
    y = e.y.to_numpy()
    p = expit(signed)
    prob = 0.015 + 0.97 * p
    gd = abs(p - y)
    gn = abs(prob - y) * 0.97 * p * (1 - p) / (prob * (1 - prob))
    del p, prob
    dan = e.dan.to_numpy()
    near = dan & (np.minimum(acc[i], acc[j]) >= 0.955) & (np.maximum(acc[i], acc[j]) <= 0.975)
    w = e.weight.to_numpy()
    bins = np.searchsorted(CUTS, g, side="right")
    reverse = signed * (y - 0.5) < 0

    def stats(weight):
        return dict(
            mass=np.bincount(bins, weights=weight),
            dan=np.bincount(bins, weights=weight * dan),
            near=np.bincount(bins, weights=weight * near),
            reverse=np.bincount(bins, weights=weight * reverse),
            grad_bt=np.bincount(bins, weights=weight * gd),
            grad_fixed=np.bincount(bins, weights=weight * gn),
        )

    out = {}
    for arm in ARMS:
        q = w * preference(g, arm)
        sums = stats(q)
        out[arm] = dict(
            normalizer=float(q.sum() / w.sum()),
            share={k: (v / v.sum()).tolist() for k, v in sums.items()},
            rate={k: (v / sums["mass"]).tolist() for k, v in sums.items()},
            all={k: float(v.sum() / q.sum()) for k, v in sums.items()},
        )
    return out


def sample(rows, scores, arm, ref, seed=data.SEED):
    """Match the Combo92 sampler exactly for base. For a tilted arm reject the entire draw, including the period."""
    rows = rows.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    assert rows.split.eq("train").all()
    tab = rows.groupby("player_id").high.agg(["size", "sum"])
    n, h = tab["size"].to_numpy(), tab["sum"].to_numpy()
    start = np.cumsum(n) - n
    prob = (n * (n - 1) - h * (h - 1)) / np.maximum(1, n - 1)
    prob /= prob.sum()
    cdf = np.cumsum(prob)
    cdf /= cdf[-1]
    high = rows.high.to_numpy()
    charts = rows.beatmap_id.to_numpy()
    d = rows.beatmap_id.map(scores).to_numpy()
    loss = rows.loss.to_numpy(float)
    trig = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    rng = np.random.default_rng(seed)
    plan = []
    seen = groups = proposals = 0
    count_bins = np.zeros(len(CUTS) + 1)
    weight_bins = np.zeros_like(count_bins)
    drawn = set()
    # Use the original control's targets, not the realized counts after whole-group rounding.
    controls = [
        json.loads((data.p4.RUN_DIR / f"pool30/A/A/{seed}/{stage}/config.json").read_text())
        for stage in ("warm", "joint")
    ]
    steps, views = ref["steps"], [ctrl["total_views"] for ctrl in controls]
    total_dan = total_near = 0.0
    for count, goal in zip(steps, views, strict=True):
        offset = len(plan)
        for step in range(count - offset):
            target = (
                goal * (step + 1) / (count - offset)
                if not offset
                else views[0] + (goal - views[0]) * (step + 1) / (count - offset)
            )
            width = int(np.clip(np.rint((target - seen) / (seen / groups if groups else 13)), 4, 6))
            positions, items = {}, []
            for g in np.searchsorted(cdf, rng.random(width), side="right"):
                while True:
                    k = min(6, int(n[g]))
                    ia, ib = trig[k]
                    while True:
                        idx = start[g] + rng.choice(int(n[g]), size=k, replace=False)
                        mask = ~(high[idx[ia]] & high[idx[ib]])
                        if rng.random() * len(ia) < mask.sum():
                            break
                    a, b = ia[mask], ib[mask]
                    u, v = idx[a], idx[b]
                    gap = np.abs(d[u] - d[v])
                    r = preference(gap, arm)
                    proposals += 1
                    if arm == "base" or rng.random() < r.mean():
                        break
                    g = np.searchsorted(cdf, rng.random(), side="right")
                loc = np.array([positions.setdefault(int(c), len(positions)) for c in charts[idx]])
                y = 0.5 * (1 + np.sign(loss[v] - loss[u]))
                weight = (r / (width * r.sum())).astype(np.float32)
                items.append((loc[a], loc[b], y.astype(np.float32), weight))
                bins = np.searchsorted(CUTS, gap, side="right")
                count_bins += np.bincount(bins, minlength=len(count_bins))
                weight_bins += np.bincount(bins, weights=weight, minlength=len(count_bins))
                drawn.update((min(i, j), max(i, j)) for i, j in zip(u, v))
                dan = (loss[u] <= np.log1p(-0.965)) != (loss[v] <= np.log1p(-0.965))
                near = (
                    dan
                    & (np.minimum(loss[u], loss[v]) >= np.log1p(-0.975))
                    & (np.maximum(loss[u], loss[v]) <= np.log1p(-0.955))
                )
                total_dan += weight[dan].sum(dtype=float)
                total_near += weight[near].sum(dtype=float)
            batch = (list(positions), *(np.concatenate(z) for z in zip(*items, strict=True)))
            assert np.isclose(batch[4].sum(), 1)
            plan.append(batch)
            seen += len(batch[3])
            groups += width
        assert abs(seen - goal) < 100
    digest = data.train.plan_digest(plan)
    if arm == "base":
        assert digest == ref["digest"]
    return plan, dict(
        steps=len(plan),
        draws=seen,
        unique_pairs=len(drawn),
        chart_forwards=sum(len(x[0]) for x in plan),
        charts=len(set(i for x in plan for i in x[0])),
        acceptance=groups / proposals,
        draws_by_gap=(count_bins / seen).tolist(),
        mass_by_gap=(weight_bins / len(plan)).tolist(),
        digest=digest,
        dan=total_dan / len(plan),
        near=total_near / len(plan),
    )


def main():
    rows, edges = data.load("train")
    scores = train_scores()
    out = dict(cuts=CUTS.tolist(), exact=exact(rows, edges, scores), preview={})
    ref = json.loads((data.PLAN / "plans.json").read_text())["plans"]["1"]
    for arm in ARMS:
        _, stats = sample(rows, scores, arm, ref)
        out["preview"][arm] = stats
        print(arm, stats, flush=True)
    data.train.dump(OUT, out)


if __name__ == "__main__":
    main()
