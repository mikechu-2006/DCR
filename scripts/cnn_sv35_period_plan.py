"""Matched A995 train-only draws for whole-period exclusion. No held-out records."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_train as train, cnn_p4 as p4
from scripts import (
    cnn_sv35_exp_filter as filt,
    cnn_sv35_nocap_plan as archive,
    cnn_sv35_open_bounds as bounds,
)

ROOT = p4.RUN_DIR / "period"
RULES = ("B", "C")
TRI = {i: np.triu_indices(i, 1) for i in range(2, 7)}


def reference():
    scores, digests = [], []
    for seed in range(3):
        folder = p4.RUN_DIR / "equiv/extension/50" / str(seed)
        res = json.loads((folder / "result.json").read_text())
        cfg = res["config"]
        assert (
            cfg["seed"] == seed
            and cfg["code"] == "HA"
            and cfg["target"] == 50
            and cfg["protocol"] == p4.PROTOCOL
        )
        path = folder / "train_scores.csv"
        digest = train.digest(path)
        assert digest == res["files"][path.name]
        digests.append(digest)
        scores.append(
            pd.read_csv(path, float_precision="round_trip")
            .set_index("beatmap_id", verify_integrity=True)
            .score
        )
    return pd.concat(scores, axis=1).mean(axis=1, skipna=False), digests


def masks(rows):
    seg, _, n, plays, total, _, _ = filt.period_scores(rows, 5.0)
    ell, d = rows.loss.to_numpy(float), rows.score.to_numpy(float)
    assert np.isfinite(d).all() and (ell >= bounds.CAP).all() and (ell < bounds.FLOOR).all()
    groups = [v for v in rows.groupby("player_id", sort=False).indices.values() if len(v) > 1]
    far = np.zeros_like(n)
    for i, j in bounds.pair_blocks(groups):
        gap = d[j] - d[i]
        rev = (gap * (ell[j] - ell[i]) < 0) & (np.abs(gap) >= 6)
        far += np.bincount(seg[i[rev]], minlength=len(n))
    score = total / plays
    drop = dict(B=(far > 0) | (score > 350), C=score > 120)
    return seg, n, far, drop


def batch(groups, charts, loss):
    index, parts = {}, []
    for r in groups:
        loc = np.array([index.setdefault(int(c), len(index)) for c in charts[r]])
        i, j = TRI[len(r)]
        y = 0.5 + 0.5 * np.sign(loss[r[j]] - loss[r[i]])
        parts.append((loc[i], loc[j], y.astype(np.float32), np.full(len(i), 0.25 / len(i), np.float32)))
    record = (list(index), *(np.concatenate(v) for v in zip(*parts, strict=True)))
    assert len(groups) == 4 and (record[1] != record[2]).all() and abs(record[4].sum() - 1) < 1e-5
    return record


def replay(rows, n, drop, seed, steps):
    """Never consume an extra draw from A. Couple B/C by first accepted proposal per slot."""
    charts, loss = rows.beatmap_id.to_numpy(), rows.loss.to_numpy(float)
    starts = np.cumsum(n) - n
    assert np.array_equal(rows.groupby("player_id", sort=False).size().to_numpy(), n)
    active = n > 1
    starts, n = starts[active], n[active]
    masks = {k: x[active] for k, x in drop.items()}
    assert all((~v).any() for v in masks.values())
    prob = n / n.sum()
    cdf = np.cumsum(prob)
    cdf /= cdf[-1]
    rng = np.random.default_rng(seed)
    plans = {k: [] for k in ("A", *RULES)}
    replaced = dict.fromkeys(RULES, 0)
    shared = 0
    for step in range(steps):
        draws = {k: [] for k in plans}
        for slot, g in enumerate(rng.choice(len(n), size=4, replace=True, p=prob)):
            r = starts[g] + rng.choice(int(n[g]), size=min(6, int(n[g])), replace=False)
            draws["A"].append(r)
            pending = []
            for arm in RULES:
                if masks[arm][g]:
                    pending.append(arm)
                    replaced[arm] += 1
                else:
                    draws[arm].append(r)
            if not pending:
                shared += 1
                continue
            extra = np.random.default_rng([20261220, seed, step, slot])
            while pending:
                h = np.searchsorted(cdf, extra.random(), side="right")
                accept = [arm for arm in pending if not masks[arm][h]]
                if not accept:
                    continue
                q = starts[h] + extra.choice(int(n[h]), size=min(6, int(n[h])), replace=False)
                shared += int(len(accept) == 2)
                for arm in accept:
                    draws[arm].append(q)
                    pending.remove(arm)
        for arm, groups in draws.items():
            plans[arm].append(batch(groups, charts, loss))
    return plans, replaced, shared


def save(path, plan, steps):
    ids, a, b, y, w = zip(*plan, strict=True)
    ci, pi = [np.r_[0, np.cumsum(list(map(len, col)))] for col in (ids, y)]
    np.savez_compressed(
        path,
        ci=ci,
        pi=pi,
        ids=np.concatenate(ids).astype(np.int64),
        a=np.concatenate(a).astype(np.uint8),
        b=np.concatenate(b).astype(np.uint8),
        y=np.concatenate(y),
        w=np.concatenate(w),
    )
    digest = train.plan_digest(plan)
    assert train.plan_digest(archive.unpack(path)) == digest
    return dict(
        steps=steps,
        views=[int(pi[k]) for k in steps],
        digest=digest,
        sha256=train.digest(path),
        chart_forwards=int(ci[-1]),
        unique_charts=len(set(np.concatenate(ids))),
    )


def main():
    os.umask(0o077)
    raw = p4.load_records("train")
    rows = raw.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    score, hashes = reference()
    rows["score"] = rows.beatmap_id.map(score)
    seg, n, far, drop = masks(rows)
    assert far.sum() == 3472 and not (drop["B"] & ~drop["C"]).any()
    meta = {}
    for arm, m in drop.items():
        folder = ROOT / "plans" / arm
        folder.mkdir(parents=True, exist_ok=True)
        info, _ = filt.inventory(rows, seg, ~m[seg])
        assert (int(m.sum()), info["pairs"]) == {"B": (523, 4497550), "C": (707, 4272793)}[arm]
        assert not far[~m].any()
        kept = raw[~raw.player_id.isin(rows.player_id[m[seg]])].reset_index(drop=True)
        assert len(kept) == info["records"]
        meta[arm] = dict(
            protocol=p4.PROTOCOL,
            manifest=train.digest(p4.SPLIT_INFO),
            rule=arm,
            threshold=350 if arm == "B" else 120,
            hard_ge6=arm == "B",
            base=5,
            ha50=hashes,
            train=p4.rows_hash(kept),
            removed=int(m.sum()),
            inventory=info,
            plans={},
            source=train.digest(__file__),
            filter_source=train.digest(filt.__file__),
        )
        print(arm, info, flush=True)
    for seed in range(3):
        ref = p4.manifest()["plans"][str(seed)]
        steps = [ref[k][0] for k in ("warm", "end")]
        plans, replaced, shared = replay(rows, n, drop, seed, steps[1])
        assert train.plan_digest(plans["A"]) == ref["sha256"]
        for arm in RULES:
            desc = save(ROOT / "plans" / arm / f"{seed}.npz", plans[arm], steps)
            desc.update(
                replaced=replaced[arm], shared_bc=shared, slots=4 * steps[1], baseline=ref["sha256"]
            )
            meta[arm]["plans"][str(seed)] = desc
            print(seed, arm, desc, flush=True)
    for arm in RULES:
        train.dump(ROOT / "plans" / arm / "plans.json", meta[arm])


if __name__ == "__main__":
    main()
