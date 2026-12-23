"""Export a single matched seed's extra draws. Account IDs and skill proxies stay local."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_plan as base  # noqa: E402

ROOT = base.ROOT / "budget"
PLAN = ROOT / "plans"
SEED = 0
ARMS = ("N", "L", "F", "P")
CAP = np.log1p(-.995)
PASS = np.log1p(-.965)
MARGIN = 3.
train = base.train


def reference():
    """Frozen chart scores from A only. No use of V's predictions to decide updates."""
    d, hashes = [], {}
    for s in range(3):
        folder = base.ROOT / "A" / str(s)
        path = folder / "train_scores.csv"
        hashes[str(s)] = train.digest(path)
        if hashes[str(s)] != json.loads((folder/"result.json").read_text())["files"][path.name]:
            raise ValueError("Unexpected chart reference")
        d.append(pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True).score)
    return (d[0]+d[1]+d[2])/3, hashes


def easy_flags(frame, scores, margin=MARGIN):
    # With a positive margin neither endpoint can qualify as one of the three witnesses:
    # d_witness >= max(d_i,d_j)+margin. Thus this pair decision excludes both outcomes.
    if margin <= 0:
        raise ValueError("A strictly positive skill margin is required")
    d = frame.beatmap_id.map(scores)
    if not np.isfinite(d).all():
        raise ValueError("Missing training score")
    passed = frame.loc[frame.loss.astype(float) <= PASS, ["player_id"]].copy()
    passed["score"] = d.loc[passed.index]
    ranked = passed.sort_values("score", ascending=False)
    third = ranked[ranked.groupby("player_id").cumcount() == 2].set_index("player_id").score
    return (frame.player_id.map(third) >= d + margin).to_numpy()


def replay(rows, easy, seed):
    """Replay history.sample_plan with row provenance for local masks."""
    sizes = rows.groupby("player_id").size().to_numpy()
    offsets = np.cumsum(sizes)-sizes
    offsets, sizes = offsets[sizes > 1], sizes[sizes > 1]
    prob = sizes/sizes.sum()
    charts = rows.beatmap_id.to_numpy(np.int64)
    loss = rows.loss.to_numpy(float)
    high = (loss < CAP).astype(np.int8)
    pairs = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    rng = np.random.default_rng(seed)
    while True:
        pos, segments, weights = {}, [], []
        for idx in rng.choice(len(sizes), size=4, replace=True, p=prob):
            k = min(6, int(sizes[idx]))
            sampled = offsets[idx] + rng.choice(int(sizes[idx]), size=k, replace=False)
            ci = np.array([pos.setdefault(int(c), len(pos)) for c in charts[sampled]])
            i, j = pairs[k]
            segments.append((ci[i], ci[j], sampled[i], sampled[j]))
            weights.extend([.25/len(i)]*len(i))
        ia, ib, a, b = (np.concatenate(z) for z in zip(*segments))
        y = np.where(loss[a] < loss[b], 1., np.where(loss[a] > loss[b], 0., .5))
        item = list(pos), ia, ib, y.astype(np.float32), np.array(weights, np.float32)
        yield item, high[a]+high[b], easy[a] & easy[b]


def placebo(mask, group, w, rng):
    """Exchange deleted pairs within batch, high-score stratum and exact training weight."""
    result = np.zeros_like(mask)
    for k in np.unique(group[mask]):
        for value in np.unique(w[mask & (group == k)]):
            ids = np.flatnonzero((group == k) & (w == value))
            result[ids] = rng.permutation(mask[ids])
    return result


def summarize(items, groups, keep):
    g, w, m = np.concatenate(groups), np.concatenate([i[4] for i in items]), np.concatenate(keep)
    return dict(steps=len(items), drawn=len(g), retained=int(m.sum()),
                counts=np.bincount(g[m], minlength=3).tolist(),
                mass=np.bincount(g[m], weights=w[m], minlength=3).tolist(),
                fraction=float(w[m].sum(dtype=float)/w.sum(dtype=float)),
                zero_batches=sum(not np.any(x) for x in keep))


def export(arm, items, groups, masks):
    stats = summarize(items, groups, masks)
    # One global multiplier retains relative record weights among all surviving pairs.
    # A zero weight removes every gradient from that observation, while keeping compute paired.
    plan = [(ids, a, b, y, w*keep/np.float32(stats["fraction"])) for (ids, a, b, y, w), keep in
            zip(items, masks, strict=True)]
    ids, a, b, y, w = zip(*plan, strict=True)
    ci, pi = [np.r_[0, np.cumsum(list(map(len, x)))] for x in (ids, y)]
    path = PLAN / (arm+".npz")
    with path.open("wb") as stream:
        np.savez_compressed(stream, ci=ci, pi=pi, ids=np.concatenate(ids).astype(np.int64),
                            a=np.concatenate(a).astype(np.uint8), b=np.concatenate(b).astype(np.uint8),
                            y=np.concatenate(y), w=np.concatenate(w))
    digest = train.plan_digest(plan)
    if train.plan_digest(base.unpack(path)) != digest:
        raise ValueError("Draws changed during serialization")
    stats.update(digest=digest, sha256=train.digest(path))
    print(arm, stats, flush=True)
    return stats


def main():
    from dcr import cnn_p4_nocap as p4
    from scripts import cnn_sv35_augment_extension as old

    os.umask(0o077)
    PLAN.mkdir(exist_ok=True, parents=True)
    prev = json.loads((base.PLAN/"plans.json").read_text())["plans"][str(SEED)]
    parent = json.loads((base.ROOT/"V"/str(SEED)/"result.json").read_text())
    if parent["config"]["schedule"] != prev["digest"]:
        raise ValueError("V differs from base schedule")
    old_tail, offset, before, _, through = old.schedule(SEED, 50)
    target = before + sum(len(x[1]) for x in old_tail)
    steps_old = offset+len(old_tail)
    d, hashes = reference()
    rows = p4.load_records("train").sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    easy = easy_flags(rows, d)
    items, groups, reject = [], [], []
    count = 0
    start = prev["steps"][-1]
    for item, group, both in replay(rows, easy, SEED):
        items.append(item)
        groups.append(group)
        reject.append(both)
        count += int((group == 0).sum())
        if count >= target:
            break
    if train.plan_digest(items[:start]) != prev["digest"] or len(items) <= start:
        raise ValueError("Nocap prefix mismatch")
    # Also compare the complete stream with the official sampler, including the new suffix.
    draws = sum(len(x[1]) for x in items)
    if train.plan_digest(p4.training_plan(SEED, draws)) != train.plan_digest(items):
        raise ValueError("Suffix is not a continuation of the P4 sampler")
    keep = [np.ones(len(g), bool) for g in groups]
    prefix = summarize(items[:start], groups[:start], keep[:start])
    print("V prefix", prefix, "O target", target, flush=True)
    items, groups, reject, keep = [x[start:] for x in (items, groups, reject, keep)]
    old_items = p4.capped.training_plan(SEED, 60*(steps_old+len(items)))
    if train.plan_digest(old_items[:steps_old]) != through:
        raise ValueError("Wrong old-data stream")
    old_items = old_items[steps_old:steps_old+len(items)]
    if len(old_items) != len(items):
        raise ValueError("Short control")
    old_groups = [np.zeros(len(x[1]), np.int8) for x in old_items]
    placebo_seed = 20261219
    rng = np.random.default_rng(placebo_seed)
    random = [placebo(m, g, item[4], rng) for item, g, m in zip(items, groups, reject, strict=True)]
    plans = dict(N=export("N", items, groups, keep),
                 L=export("L", old_items, old_groups, [g == 0 for g in old_groups]),
                 F=export("F", items, groups, [~m for m in reject]),
                 P=export("P", items, groups, [~m for m in random]))
    for k in ("counts", "mass", "retained", "fraction", "zero_batches"):
        if plans["F"][k] != plans["P"][k]:
            raise ValueError("Unmatched random control")
    meta = dict(protocol=base.PROTOCOL, seed=SEED, start=start, parent=parent["files"]["final.pt"],
                parent_state=parent["state"], prefix=prefix, prefix_digest=prev["digest"],
                old_target=target, old_steps=steps_old, old_digest=through, charts=hashes,
                old_rows=p4.capped.manifest()["coverage"]["train"]["rows_sha256"],
                margin=MARGIN, qualifying=.965, witness_count=3, placebo_seed=placebo_seed,
                common_rejected=int(sum((m & r).sum() for m, r in zip(reject, random, strict=True))),
                plan_script=train.digest(__file__), plans=plans)
    train.dump(PLAN/"budget.json", meta)


if __name__ == "__main__":
    main()
