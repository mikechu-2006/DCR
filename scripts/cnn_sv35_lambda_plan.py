"""Pair three train-only proposals to archived period C groups, retaining fold, size and support."""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_sampling as sam, cnn_sv35_period_c_oracle as c
from scripts import cnn_sv35_period_plan as base

ROOT = base.p4.RUN_DIR / "lambda30"
ARMS = ("L1", "L3", "Gentle")
POLICY = sam.fit.ROOT / "a995_c_groups.json"


def read(path):
    return json.loads(path.read_text())


def anchors(seed, steps, rows):
    # Replay the original C replacement stream, including the raw A995 row order.
    raw = (
        base.p4.load_records("train")
        .sort_values(["player_id", "beatmap_id"])
        .reset_index(drop=True)
    )
    raw["score"] = raw.beatmap_id.map(base.reference()[0])
    seg, n, _, drop = base.masks(raw)
    idx = ~drop["C"][seg]
    lookup = np.where(idx, idx.cumsum() - 1, -1)
    np.testing.assert_array_equal(raw.beatmap_id.to_numpy()[idx], rows.beatmap_id)
    np.testing.assert_array_equal(raw.player_id.to_numpy()[idx], rows.player_id)
    # Both B and C consume the archived replacement RNG before an accepted C draw.
    with patch.object(base, "batch", lambda groups, charts, loss: groups):
        replay, _, _ = base.replay(raw, n, drop, seed, steps)
    for groups in replay["C"]:
        assert all(idx[g].all() for g in groups)
        yield [lookup[g] for g in groups]


def cells(rows):
    tab = rows.groupby("player_id", sort=False)
    n = tab.size().to_numpy()
    fold = tab.fold.first().to_numpy()
    start = np.cumsum(n) - n
    buckets = {}
    for f in range(5):
        for k in range(2, 7):
            mask = (fold == f) & (np.minimum(n, 6) == k)
            cdf = n[mask].cumsum()
            if len(cdf):
                buckets[f, k] = start[mask], n[mask], cdf / cdf[-1]
    return buckets


def probabilities(z, entry):
    if entry is None:
        return 1.0, 1.0
    cuts, rms = entry
    x = rms[np.searchsorted(cuts, z, side="right")] / rms.max()
    return x, x**3


def sample(rows, table, ha, pol, seed, ref):
    folds = rows.fold.to_numpy()
    chart = rows.chart.to_numpy()
    ids = rows.beatmap_id.to_numpy()
    loss = rows.loss.to_numpy()
    d, u, count, beta = table
    v = np.exp(2 * u)
    pools = cells(rows)
    plans = {a: [] for a in ("Base", *ARMS)}
    shared = {a: 0 for a in ARMS}
    unchanged = 0
    for step, orig in enumerate(anchors(seed, ref["steps"][-1], rows)):
        plans["Base"].append(base.batch(orig, ids, loss))
        groups = {a: [] for a in ARMS}
        weights = []
        for slot, initial in enumerate(orig):
            rng = np.random.default_rng([20261221, seed, step, slot])
            k = len(initial)
            i, j = base.TRI[k]
            f = folds[initial[0]]
            start, n, cdf = pools[f, k]
            entry = pol.get((f, len(i)))
            if entry is None or not np.all(count[f, chart[initial]] > 0):
                for a in ARMS:
                    groups[a].append(initial)
                weights.append(np.full(len(i), 0.25 / len(i), np.float32))
                unchanged += 1
                continue
            pending = set(ARMS)
            r = initial
            while True:
                ch = chart[r]
                if np.all(count[f, ch] > 0):
                    ci, cj = ch[i], ch[j]
                    z = beta[f] * np.mean(
                        np.abs(d[f, ci] - d[f, cj]) * np.sqrt(2 / (v[f, ci] + v[f, cj]))
                    )
                    p1, p3 = probabilities(z, entry)
                    pref = sam.gap.preference(abs(ha[ci] - ha[cj]), "gentle")
                    uniform = rng.random()
                    for arm, p in zip(ARMS, (p1, p3, pref.mean()), strict=True):
                        if arm in pending and uniform < p:
                            pending.remove(arm)
                            groups[arm].append(r)
                            if arm == "Gentle":
                                weights.append(
                                    (pref * (0.25 / pref.sum())).astype(np.float32)
                                )
                    if not pending:
                        break
                h = np.searchsorted(cdf, rng.random(), side="right")
                r = start[h] + rng.choice(int(n[h]), size=k, replace=False)
        for arm in ARMS:
            for a, b in zip(orig, groups[arm], strict=True):
                assert len(a) == len(b) and np.all(folds[b] == folds[a[0]])
                shared[arm] += int(np.array_equal(a, b))
            batch = base.batch(groups[arm], ids, loss)
            if arm == "Gentle":
                batch = (*batch[:-1], np.concatenate(weights))
            assert (
                len(batch[3]) == len(plans["Base"][-1][3])
                and abs(batch[4].sum() - 1) < 1e-6
            )
            plans[arm].append(batch)
    assert base.train.plan_digest(plans["Base"]) == ref["digest"]
    return plans, shared, unchanged


def audit(plan, scores):
    mass = np.zeros(4)
    freq = np.zeros(4)
    for ids, i, j, _, w in plan:
        d = np.array([scores[t] for t in ids])
        b = np.searchsorted([0.5, 1, 3], abs(d[j] - d[i]), side="right")
        mass += np.bincount(b, weights=w, minlength=4)
        freq += np.bincount(b, minlength=4)
    return dict(
        mass=(mass / mass.sum()).tolist(), appearance=(freq / freq.sum()).tolist()
    )


def main():
    os.umask(0o077)
    edges, rows, table, ha = sam.fetch(c.KEY)
    del edges
    rows = rows.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    scores = dict(zip(rows.beatmap_id, ha[rows.chart.to_numpy()]))
    pol = {
        tuple(map(int, k.split("/"))): (np.array(v["split"]), np.array(v["rms"]))
        for k, v in read(POLICY)["policies"]["z"].items()
    }
    prior = read(c.META)
    meta = {
        arm: dict(
            protocol=prior["protocol"],
            manifest=prior["manifest"],
            train=prior["train"],
            period="C",
            policy=arm,
            period_manifest=base.train.digest(c.META),
            oracle=base.train.digest(sam.fit.ROOT / "a995_c.npz"),
            bins=base.train.digest(POLICY),
            gentle=base.train.digest(sam.gap.__file__),
            planner=base.train.digest(__file__),
            plans={},
        )
        for arm in ARMS
    }
    for seed in range(3):
        ref = prior["plans"][str(seed)]
        plans, shared, unchanged = sample(rows, table, ha, pol, seed, ref)
        print(seed, "base", audit(plans["Base"], scores), flush=True)
        for arm in ARMS:
            folder = ROOT / "plans" / arm
            folder.mkdir(exist_ok=True, parents=True)
            record = base.save(folder / f"{seed}.npz", plans[arm], ref["steps"])
            assert record["views"] == ref["views"]
            record.update(
                audit(plans[arm], scores),
                baseline=ref["digest"],
                shared=shared[arm],
                fallback=unchanged,
                slots=4 * len(plans[arm]),
            )
            meta[arm]["plans"][str(seed)] = record
            print(arm, seed, record, flush=True)
    for arm in ARMS:
        base.train.dump(ROOT / "plans" / arm / "plans.json", meta[arm])


if __name__ == "__main__":
    main()
