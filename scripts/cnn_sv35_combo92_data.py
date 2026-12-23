"""Build combo92 train/val and the shared anonymous seed-1 Pool30 schedule. No test split."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_history_train as train
from scripts import cnn_sv35_combo_trim as audit, cnn_sv35_nocap_plan as archive

PROTOCOL = "cnn_p4_fixed180_combo92_s1_sv35"
DATA = p4.ROOT / "data/processed" / PROTOCOL
MANIFEST = p4.ROOT / "manifests" / (PROTOCOL + ".json")
ROOT = p4.RUN_DIR / "combo92"
PLAN = ROOT / "plans"
SEED = 1
CAP = np.log1p(-0.995)


def generate(part):
    if part not in ("train", "val"):
        raise ValueError(part)
    ref = json.loads(audit.OUT.read_text())[part]
    orig, _, _, hashes, _, _ = audit.study.b.load(part)
    assert hashes == ref["ha50"]
    rows = orig[orig.loss.to_numpy(float) < np.log1p(-0.92)].reset_index(drop=True)
    seg, i, j, masks, marked = audit.choose(rows)
    keep = masks["combo0"]
    assert marked == ref["marked"] and np.array_equal(keep[i], keep[j])
    sub = rows[keep].drop(columns=["score", "time_s"]).reset_index(drop=True)
    remap = keep.cumsum() - 1
    ok = keep[i]
    i, j = remap[i[ok]].astype(np.int32), remap[j[ok]].astype(np.int32)
    loss = sub.loss.to_numpy(float)
    n = sub.groupby("player_id").beatmap_id.transform("size").to_numpy()
    y = (1 + np.sign(loss[j] - loss[i])) * 0.5
    w = 2 / (n[i] - 1)
    dan = (loss[i] <= np.log1p(-0.965)) != (loss[j] <= np.log1p(-0.965))
    stats = ref["arms"]["combo0"]
    assert len(i) == stats["pairs"] and int(dan.sum()) == stats["dan"]
    assert not ((loss[i] < CAP) & (loss[j] < CAP)).any()
    assert not sub.duplicated(["player_id", "beatmap_id"]).any()
    np.testing.assert_allclose(w.sum(), stats["mass"])
    # Keep all surviving records, including singletons. The mask lives in the pair table.
    sub["high"] = loss < CAP
    path = DATA / f"{part}.parquet"
    sub.to_parquet(path, index=False)
    edge = DATA / f"{part}_pairs.parquet"
    pd.DataFrame(dict(ia=i, ib=j, y=y.astype(np.float32), weight=w, dan=dan)).to_parquet(
        edge, index=False, compression="zstd"
    )
    info = dict(
        ha50=hashes,
        removed=marked,
        rows_sha256=p4.rows_hash(sub),
        sha256=train.digest(path),
        edges_sha256=train.digest(edge),
        **{
            k: stats[k]
            for k in ["records", "periods", "accounts", "active_records", "charts", "pairs", "dan", "mass"]
        },
    )
    print(part, info, flush=True)
    return sub, info


def load(part):
    if part not in ("train", "val"):
        raise ValueError(part)
    meta = json.loads(MANIFEST.read_text())
    info = meta["coverage"][part]
    path = DATA / f"{part}.parquet"
    edges = DATA / f"{part}_pairs.parquet"
    assert (
        meta["protocol"] == PROTOCOL
        and train.digest(path) == info["sha256"]
        and train.digest(edges) == info["edges_sha256"]
    )
    rows = pd.read_parquet(path)
    assert p4.rows_hash(rows) == info["rows_sha256"] and rows.split.eq(part).all()
    return rows, pd.read_parquet(edges)


def plan_for(records, steps, views):
    """Sample with expected pair mass proportional to 2/(n-1), excluding HH edges."""
    rows = records.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    assert rows.split.eq("train").all()
    tab = rows.groupby("player_id").high.agg(["size", "sum"])
    n, h = tab["size"].to_numpy(), tab["sum"].to_numpy()
    start = np.cumsum(n) - n
    prob = (n * (n - 1) - h * (h - 1)) / np.maximum(1, n - 1)
    prob /= prob.sum()
    high = rows.high.to_numpy()
    charts = rows.beatmap_id.to_numpy()
    loss = rows.loss.to_numpy(float)
    trig = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    rng = np.random.default_rng(SEED)
    plan = []
    seen = 0
    groups = 0
    for count, goal in zip(steps, views, strict=True):
        offset = len(plan)
        for step in range(count - offset):
            target = (
                goal * (step + 1) / (count - offset)
                if not offset
                else views[0] + (goal - views[0]) * (step + 1) / (count - offset)
            )
            # Group count is decided before this step's random draws, never using their labels.
            width = int(np.clip(np.rint((target - seen) / (seen / groups if groups else 13)), 4, 6))
            positions, items = {}, []
            for g in rng.choice(len(n), size=width, p=prob):
                k = min(6, int(n[g]))
                ia, ib = trig[k]
                # Accept each subset proportional to its number of eligible pairs.
                # Then averaging over its eligible pairs is unbiased within the period.
                while True:
                    idx = start[g] + rng.choice(int(n[g]), size=k, replace=False)
                    mask = ~(high[idx[ia]] & high[idx[ib]])
                    if rng.random() * len(ia) < mask.sum():
                        break
                loc = np.array([positions.setdefault(int(c), len(positions)) for c in charts[idx]])
                a, b = ia[mask], ib[mask]
                y = 0.5 * (1 + np.sign(loss[idx[b]] - loss[idx[a]]))
                items.append(
                    (loc[a], loc[b], y.astype(np.float32), np.full(len(a), 1 / (width * len(a)), np.float32))
                )
            batch = (list(positions), *(np.concatenate(z) for z in zip(*items, strict=True)))
            assert np.isclose(batch[4].sum(), 1) and np.all(batch[1] != batch[2])
            plan.append(batch)
            seen += len(batch[3])
            groups += width
        print("stage", len(plan), seen, "target", goal, flush=True)
        assert abs(seen - goal) < 100
    return plan


def export(rows):
    cfg = json.loads((p4.RUN_DIR / f"pool30/A/A/{SEED}/joint/config.json").read_text())
    cfg0 = json.loads((p4.RUN_DIR / f"pool30/A/A/{SEED}/warm/config.json").read_text())
    steps = [cfg0["steps"], cfg["offset"] + cfg["steps"]]
    plan = plan_for(rows, steps, [cfg0["total_views"], cfg["total_views"]])
    ids, a, b, y, w = zip(*plan, strict=True)
    ci, pi = [np.r_[0, np.cumsum(list(map(len, x)))] for x in (ids, y)]
    path = PLAN / f"{SEED}.npz"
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
    DATA.mkdir(exist_ok=True, parents=True)
    PLAN.mkdir(exist_ok=True, parents=True)
    rows, tr = generate("train")
    val, va = generate("val")
    for k in ("player_id_base", "beatmap_id"):
        assert not set(rows[k]) & set(val[k])
    meta = dict(
        protocol=PROTOCOL,
        parent=audit.study.b.f.bounds.nocap.PROTOCOL,
        floor_exclusive=0.92,
        cap_pair_only=0.995,
        far_gap=6,
        base=5,
        threshold_exclusive=350,
        trim=0,
        coverage=dict(train=tr, val=va),
        source=train.digest(__file__),
        audit_sources={
            Path(m.__file__).name: train.digest(m.__file__) for m in (audit, audit.study, audit.study.b)
        },
    )
    train.dump(MANIFEST, meta)
    ref = export(rows)
    train.dump(
        PLAN / "plans.json",
        dict(
            protocol=PROTOCOL,
            manifest=train.digest(MANIFEST),
            train=tr["rows_sha256"],
            plans={str(SEED): ref},
        ),
    )
    print(ref, flush=True)


if __name__ == "__main__":
    main()
