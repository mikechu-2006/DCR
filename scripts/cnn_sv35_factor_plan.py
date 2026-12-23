"""Train-only, paired 30k×10 prefixes and fresh 20k×10 continuations for Factor50.

All Oracle draws use the same frozen, cross-player period C table. A/C use
raw rows, B/D use selected rows. Replay the three existing prefixes and export
only the new C prefix and one anonymous continuation per row and seed.
"""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_period_c as clean
from scripts import cnn_sv35_lambda_plan as lam

base, read = lam.base, lam.read
train, p4 = base.train, base.p4
PLAN = p4.RUN_DIR / "factor50/plans"
L1_META = lam.ROOT / "plans/L1/plans.json"
ORACLE = lam.sam.fit.ROOT / "a995_c.npz"
ARMS = ("C30", "A", "B", "C", "D")


def inputs():
    """Map the original train rows into the locked period C Oracle chart order."""
    selected = clean.load_records("train")
    raw = p4.load_records("train").sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    scores, hashes = base.reference()
    assert hashes == clean.manifest()["ha50"]
    raw["score"] = raw.beatmap_id.map(scores)
    seg, sizes, _, drop = base.masks(raw)
    keep = ~drop["C"][seg]
    filtered = selected.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw.loc[keep, filtered.columns].reset_index(drop=True), filtered)
    lookup = np.where(keep, keep.cumsum() - 1, -1)

    meta = read(L1_META)
    assert meta["train"] == clean.manifest()["train"]
    assert meta["oracle"] == train.digest(ORACLE) and meta["bins"] == train.digest(lam.POLICY)
    assert meta["planner"] == train.digest(lam.__file__)
    with np.load(ORACLE) as tab:
        for key, value in lam.sam.fit.metadata("a995_c").items():
            assert tab[key].item() == value
        d, u, count, beta = (tab[k] for k in ("d", "u", "count", "beta"))
    ids = pd.Index(np.sort(selected.beatmap_id.unique()))
    assert d.shape == u.shape == count.shape == (5, len(ids))
    # -1 (only seen in excluded periods) indexes an explicitly unsupported sentinel.
    raw["chart"] = ids.get_indexer(raw.beatmap_id)
    table = d, np.exp(2 * u), np.pad(count, ((0, 0), (0, 1))), beta
    raw["fold"] = (pd.util.hash_pandas_object(raw.player_id_base.astype(str), index=False).to_numpy() % 5).astype(np.int8)
    assert raw.groupby("player_id").fold.nunique().max() == 1
    pol = {
        tuple(map(int, k.split("/"))): (np.array(v["split"]), np.array(v["rms"]))
        for k, v in read(lam.POLICY)["policies"]["z"].items()
    }
    return raw, raw[keep].reset_index(drop=True), sizes, drop, lookup, table, pol, scores.to_dict()


def draw(initial, rng, folds, chart, pools, table, pol):
    """First accepted λ=1 draw in the anchor's fold and size, or exact fallback."""
    d, v, count, beta = table
    k, f = len(initial), folds[initial[0]]
    i, j = base.TRI[k]
    entry = pol.get((f, len(i)))
    if entry is None or not np.all(count[f, chart[initial]] > 0):
        return initial, True
    start, n, cdf = pools[f, k]
    r = initial
    while True:
        ch = chart[r]
        if np.all(count[f, ch] > 0):
            ci, cj = ch[i], ch[j]
            z = beta[f] * np.mean(
                np.abs(d[f, ci] - d[f, cj]) * np.sqrt(2 / (v[f, ci] + v[f, cj]))
            )
            if rng.random() < lam.probabilities(z, entry)[0]:
                return r, False
        h = np.searchsorted(cdf, rng.random(), side="right")
        r = start[h] + rng.choice(int(n[h]), size=k, replace=False)


def paired(rows, anchors, seed, table, pol):
    """Seed the proposal stream by absolute step, including the prefix."""
    folds, chart = rows.fold.to_numpy(), rows.chart.to_numpy()
    ids, loss = rows.beatmap_id.to_numpy(), rows.loss.to_numpy(float)
    pools = lam.cells(rows)
    plain, oracle = [], []
    stats = np.zeros((len(anchors), 2), dtype=np.int64)
    for step, orig in enumerate(anchors):
        groups = []
        for slot, initial in enumerate(orig):
            assert (initial >= 0).all()
            rng = np.random.default_rng([20261221, seed, step, slot])
            r, fallback = draw(initial, rng, folds, chart, pools, table, pol)
            assert len(r) == len(initial) and np.all(folds[r] == folds[initial[0]])
            groups.append(r)
            stats[step, 0] += np.array_equal(initial, r)
            stats[step, 1] += fallback
        plain.append(base.batch(orig, ids, loss))
        oracle.append(base.batch(groups, ids, loss))
        np.testing.assert_array_equal(plain[-1][4], oracle[-1][4])
    return plain, oracle, stats


def info(plan, steps):
    return dict(steps=steps, views=[sum(len(x[3]) for x in plan[:n]) for n in steps],
                digest=train.plan_digest(plan))


def build(seed, ctx, meta):
    raw, selected, sizes, drop, lookup, table, pol, scores = ctx
    key = str(seed)
    ref = p4.manifest()["plans"][key]
    warm, end = steps = [ref[k][0] for k in ("warm", "end")]
    ext = end - warm
    # Retain even the retired historical B replacement stream so the exact
    # selected-row baseline is reproduced before advancing to fresh steps.
    with patch.object(base, "batch", lambda groups, charts, loss: groups):
        groups, _, _ = base.replay(raw, sizes, drop, seed, end + ext)
    saved = {}
    for plain, oracle, rows, initial in [
        ("A", "C", raw, groups["A"]),
        ("B", "D", selected, [[lookup[r] for r in g] for g in groups["C"]]),
    ]:
        plans, proposal, stats = paired(rows, initial, seed, table, pol)
        previous = info(plans[:end], steps)
        head = info(proposal[:end], steps)
        if plain == "A":
            assert previous["digest"] == ref["sha256"]
            assert previous["views"] == [ref[k][1] for k in ("warm", "end")]
            ha = read(p4.RUN_DIR / "equiv/extension/50" / key / "config.json")
            assert ha["plan"] == train.plan_digest(plans[end:])
            assert ha["through"] == train.plan_digest(plans)
            saved["C30"] = proposal[:end], steps, None, stats[:end], previous["digest"]
        else:
            assert previous == clean.manifest()["seeds"][key]
            archived = read(L1_META)["plans"][key]
            assert all(archived[k] == v for k, v in head.items())
            assert stats[:end].sum(0).tolist() == [archived["shared"], archived["fallback"]]
        assert previous["views"] == head["views"]
        saved[plain] = plans[end:], [ext], previous, None, None
        saved[oracle] = proposal[end:], [ext], head, stats[end:], train.plan_digest(plans[end:])
    for arm in ARMS:
        draws, cuts, parent, counts, baseline = saved[arm]
        folder = PLAN / arm
        folder.mkdir(exist_ok=True, parents=True)
        entry = base.save(folder / f"{seed}.npz", draws, cuts)
        entry.update(lam.audit(draws, scores), slots=4 * len(draws))
        if parent is not None:
            entry.update(parent=parent)
        if counts is not None:
            shared, fallback = counts.sum(0).tolist()
            entry.update(shared=shared, fallback=fallback, baseline=baseline)
        meta[arm]["plans"][key] = entry
        print(seed, arm, entry["views"], entry["digest"], flush=True)
    for a, b in (("A", "C"), ("B", "D")):
        assert meta[a]["plans"][key]["views"] == meta[b]["plans"][key]["views"]
    assert meta["C"]["plans"][key]["parent"]["digest"] == meta["C30"]["plans"][key]["digest"]


def main():
    os.umask(0o077)
    ctx = inputs()
    meta = {}
    for arm in ARMS:
        filtered = arm in ("B", "D")
        meta[arm] = dict(
            arm=arm, protocol=p4.PROTOCOL, manifest=train.digest(p4.SPLIT_INFO),
            train=clean.manifest()["train"] if filtered else p4.manifest()["coverage"]["train"]["rows_sha256"],
            period="C" if filtered else "A", policy="Base" if arm in ("A", "B") else "L1",
            planner=train.digest(__file__), period_manifest=train.digest(clean.INFO),
            oracle=train.digest(ORACLE), bins=train.digest(lam.POLICY),
            oracle_cohort="a995_c", lambda_manifest=train.digest(L1_META), plans={},
        )
    for seed in (1, 0, 2):
        build(seed, ctx, meta)
    for arm in ARMS:
        train.dump(PLAN / arm / "plans.json", meta[arm])


if __name__ == "__main__":
    main()
