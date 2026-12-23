"""Replay the A995 sampler locally and align a single squared budget with each L pair."""
from pathlib import Path
import json
import os
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_plan as old

ROOT = old.p4.RUN_DIR / "midtrain"
PLAN = ROOT / "plans"
MAPPING = dict(anchor=.6, power=.7, reference=.035, lower=.1, upper=1.)


def budget(x, y):
    a = MAPPING["anchor"] * np.exp(MAPPING["power"] * (.5*(x+y) - np.log(MAPPING["reference"])))
    return np.square(a.clip(MAPPING["lower"], MAPPING["upper"])).astype(np.float32)


def replay(rows, seed, start, count):
    sizes = rows.groupby("player_id").size().to_numpy()
    offsets = np.cumsum(sizes) - sizes
    offsets, sizes = offsets[sizes > 1], sizes[sizes > 1]
    probs = sizes / sizes.sum()
    charts, loss = rows.beatmap_id.to_numpy(np.int64), rows.loss.to_numpy(float)
    pairs = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    rng = np.random.default_rng(seed)
    items, targets = [], []
    for step in range(start + count):
        pos, parts, weights = {}, [], []
        for idx in rng.choice(len(sizes), size=4, replace=True, p=probs):
            k = min(6, int(sizes[idx]))
            rec = offsets[idx] + rng.choice(int(sizes[idx]), size=k, replace=False)
            ci = np.array([pos.setdefault(int(c), len(pos)) for c in charts[rec]])
            i, j = pairs[k]
            parts.append((ci[i], ci[j], rec[i], rec[j]))
            weights.extend([.25/len(i)] * len(i))
        ia, ib, a, b = (np.concatenate(z) for z in zip(*parts))
        y = np.where(loss[a] < loss[b], 1., np.where(loss[a] > loss[b], 0., .5))
        items.append((list(pos), ia, ib, y.astype(np.float32), np.array(weights, np.float32)))
        if step >= start:
            targets.append(budget(loss[a], loss[b]))
    return items, np.concatenate(targets)


def main():
    os.umask(0o077)
    PLAN.mkdir(exist_ok=True, parents=True)
    rows = old.p4.load_records("train").sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    manifest = old.PLAN / "plans.json"
    meta = json.loads(manifest.read_text())
    if meta["train"] != old.p4.manifest()["coverage"]["train"]["rows_sha256"]:
        raise ValueError("Training data mismatch")
    for seed in range(3):
        prefix = meta["plans"][str(seed)]
        ref = meta["suffix"][str(seed)]["arms"]["Old90"]
        start = prefix["steps"][-1]
        items, delta = replay(rows, seed, start, old.STEPS)
        if (old.train.plan_digest(items[:start]) != prefix["digest"] or
                old.train.plan_digest(items[start:]) != ref["digest"] or
                len(delta) != ref["retained"] or len(delta) != ref["drawn"] or
                not np.all((delta >= .01) & (delta <= 1))):
            raise ValueError("Replay mismatch")
        w = np.concatenate([x[4] for x in items[start:]]).astype(float)
        path = PLAN / f"{seed}.npy"
        np.save(path, delta, allow_pickle=False)
        info = dict(seed=seed, mapping=MAPPING, manifest=old.train.digest(manifest),
                    script=old.train.digest(__file__), sha256=old.train.digest(path),
                    plan=ref["digest"], pairs=len(delta), steps=old.STEPS,
                    avg_a=np.average(np.sqrt(delta), weights=w),
                    upper_mass=np.average(delta == 1., weights=w))
        old.train.dump(path.with_suffix(".json"), info)
        print(info, flush=True)


if __name__ == "__main__":
    main()
