"""Select a pool on disjoint validation beatmapsets for every held-out pair. Prints JSON."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import ROOT, EvalSet  # noqa: E402
from scripts.cnn_history_groups import references, validation_rows  # noqa: E402
from scripts.cnn_history_pool_groups import ARMS, FOLD_SEED, REFS, load_pools  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402

FOCUS = [4962170, 320645]


def mapset(bid, checksum):
    raw = (ROOT / "data/osu_cache" / f"{bid}.osu").read_bytes()
    if hashlib.md5(raw).hexdigest() != checksum:
        raise ValueError(f"Chart checksum mismatch for {bid}")
    match = re.search(rb"(?im)^BeatmapSetID\s*:\s*(-?\d+)", raw)
    if match is None or int(match[1]) < 1:
        raise ValueError(f"Missing BeatmapSetID for {bid}")
    return int(match[1])


def main():
    checksums = pd.read_csv(ROOT / "manifests/report_charts.csv.gz").set_index("beatmap_id").checksum
    rows = validation_rows("evaluation_records.csv.gz", 39367)
    val = EvalSet(rows[rows.beatmap_id.isin(checksums.index)], "val")
    if (len(val.ids), len(val.rows), len(val.y)) != (1450, 39351, 96098):
        raise ValueError("Unexpected validation coverage")
    sets = np.array([mapset(bid, checksums.at[bid]) for bid in val.ids])
    unique, inverse = np.unique(sets, return_inverse=True)
    assignment = np.random.default_rng(FOLD_SEED).permutation(len(unique)) % 5
    fold = assignment[inverse]
    lo = np.minimum(fold[val.ia], fold[val.ib])
    hi = np.maximum(fold[val.ia], fold[val.ib])
    key = {bid: dict(mapset=int(sets[val.pos[bid]]), fold=int(fold[val.pos[bid]])) for bid in FOCUS}
    ref, _ = references(val)
    directory = ROOT / "runs/cnn_history/explore/pool_cpu/0/joint"
    pools = {a: load_pools(val, directory / f"{a}.csv") for a in ARMS}
    if set(pools["A"]) != set(pools["E"]) or len(pools["A"]) != 16:
        raise ValueError("Expected 15 alternatives per arm plus original")
    data = {f"{a}/{k}": v for a in ARMS for k, v in pools[a].items()}
    data.update({k: ref[name].to_numpy() for k, name in REFS.items()})
    losses = {k: np.full(len(lo), np.nan) for k in [*data, "A/selected", "E/selected"]}
    seen = np.zeros(len(lo), dtype=int)

    def summary(mask):
        avg = {k: float(np.average(v[mask], weights=val.weight[mask])) for k, v in losses.items()}
        return dict(pairs=int(mask.sum()), weight=float(val.weight[mask].sum()),
                    nll={k: avg[k] for k in (*REFS, "A/original", "A/selected", "E/original", "E/selected")},
                    gain={a: avg[f"{a}/original"] - avg[f"{a}/selected"] for a in ARMS},
                    fixed_gain={k: avg[k[:2] + "original"] - avg[k] for k in avg
                                if "/" in k and k.split("/")[1] in ("p1_0.01", "p2_0.2", "top0.01")})

    blocks = []
    for i, j in combinations_with_replacement(range(5), 2):
        held = (lo == i) & (hi == j)
        fit = (lo != i) & (lo != j) & (hi != i) & (hi != j)
        fit_sets = np.unique(sets[np.r_[val.ia[fit], val.ib[fit]]])
        held_sets = np.unique(sets[np.r_[val.ia[held], val.ib[held]]])
        if np.intersect1d(fit_sets, held_sets).size or not fit.any() or not held.any():
            raise ValueError(f"Invalid mapset partition {i}, {j}")
        seen[held] += 1
        train, chosen, with_original = {}, {}, {}
        for name, d in data.items():
            beta = fit_beta(d, val.ia[fit], val.ib[fit], val.y[fit], val.weight[fit])
            loss = val.losses(d, beta)
            train[name] = float(np.average(loss[fit], weights=val.weight[fit]))
            losses[name][held] = loss[held]
        for a in ARMS:
            ranking = sorted(pools[a], key=lambda k: (train[f"{a}/{k}"], k))
            with_original[a] = ranking[0]
            chosen[a] = next(k for k in ranking if k != "original")
            losses[f"{a}/selected"][held] = losses[f"{a}/{chosen[a]}"][held]
        blocks.append(dict(block=[i, j], fit_pairs=int(fit.sum()), chosen=chosen,
                           with_original=with_original, **summary(held)))
    if not (seen == 1).all() or not all(np.isfinite(v).all() for v in losses.values()):
        raise ValueError("Incomplete or duplicate predictions")
    focus = np.isin(val.ia, [val.pos[bid] for bid in FOCUS]) | np.isin(val.ib, [val.pos[bid] for bid in FOCUS])
    focus_sets = np.isin(sets, [p["mapset"] for p in key.values()])
    family = focus_sets[val.ia] | focus_sets[val.ib]
    print(json.dumps(dict(fold_seed=FOLD_SEED, sets=len(unique), split=np.bincount(assignment).tolist(),
                          key=key, total=summary(seen == 1), focus=summary(focus), other=summary(~focus),
                          focus_families=summary(family), other_families=summary(~family),
                          choices={a: Counter(b["chosen"][a] for b in blocks) for a in ARMS},
                          blocks=blocks), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
