#!/usr/bin/env python
"""Three-seed aggregation for the E1a paired radius comparison (B main readout).

Reads one matrix root per pretraining seed:
    ROOT/{radius}/{epoch}/{arm}/ensemble/scores_{val,test}.parquet
(so per-seed roots from fit_radius_readout_matrix.py work directly) and reports

  * per-seed B ensemble delta (L512 - L128) with player_id_base cluster bootstrap
  * the mean across seeds with a shared-resample CI
  * sign consistency and the pre-registered G1 decision fields
  * the two pre-registered chart-length subgroups.

Bootstrap resamples player clusters once and reuses the same indices for every
seed/radius, so per-seed and across-seed quantities share one resample stream.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_radius_depth as E  # noqa: E402
from fit_core_readout import fit_beta  # noqa: E402

RADII = ("l128", "l512")


def ci95(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-root", action="append", required=True,
                    help="NAME=MATRIX_ROOT (NAME is a label, e.g. s0/s1/s2)")
    ap.add_argument("--epochs-json", default='{"l128":"ep05","l512":"ep05"}',
                    help="epoch tag per radius for every seed")
    ap.add_argument("--arm", default="B")
    ap.add_argument("--split-table",
                    default=str(ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet"))
    ap.add_argument("--manifest",
                    default=str(ROOT / "data/processed/full_chart_segments.parquet"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seeds = []
    for spec in args.seed_root:
        name, _, root = spec.partition("=")
        if not name or not root:
            raise SystemExit(f"bad --seed-root {spec!r}; expected NAME=MATRIX_ROOT")
        seeds.append((name, Path(root)))
    epochs = json.loads(args.epochs_json)

    split_df = pd.read_parquet(args.split_table)
    split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)

    # score series: (seed, radius, split)
    sc = {}
    for name, root in seeds:
        for radius in RADII:
            for split in ("val", "test"):
                p = root / radius / epochs[radius] / args.arm / "ensemble" / f"scores_{split}.parquet"
                sc[(name, radius, split)] = E.load_scores(p)
    val_ids = sorted(set.intersection(*[set(sc[(n, r, "val")].index) for n, _ in seeds for r in RADII]))
    test_ids = sorted(set.intersection(*[set(sc[(n, r, "test")].index) for n, _ in seeds for r in RADII]))
    val_pd = E.build_pairs(split_df, "val", val_ids, args.seed, "agg")
    test_pd = E.build_pairs(split_df, "test", test_ids, args.seed, "agg")

    # per (seed, radius): beta on val, test loss sums for bootstrap
    beta, sums, val_rec = {}, {}, {}
    for name, _ in seeds:
        for radius in RADII:
            xv = sc[(name, radius, "val")].reindex(val_ids).to_numpy(np.float64)
            xt = sc[(name, radius, "test")].reindex(test_ids).to_numpy(np.float64)
            b, _ = fit_beta(xv, val_pd["ia"], val_pd["ib"], val_pd["y"], val_pd["w"])
            beta[(name, radius)] = float(b)
            val_rec[(name, radius)] = E.record_of(E.sums_from_loss(
                E.loss_values(xv, b, val_pd), val_pd["w"], val_pd["cl"], val_pd["n_cl"]))
            sums[(name, radius)] = E.sums_from_loss(
                E.loss_values(xt, b, test_pd), test_pd["w"], test_pd["cl"], test_pd["n_cl"])

    keys = [(n, r) for n, _ in seeds for r in RADII]
    mat = E.bootstrap_records([sums[k] for k in keys], test_pd["n_cl"], args.reps,
                              "e1a_seeds", args.seed)
    pos = {k: i for i, k in enumerate(keys)}

    def rec(k):
        return E.record_of(sums[k])

    per_seed = {}
    deltas = []
    for name, _ in seeds:
        vec = mat[:, pos[(name, "l512")]] - mat[:, pos[(name, "l128")]]
        deltas.append(float(rec((name, "l512")) - rec((name, "l128"))))
        per_seed[name] = {
            "l128_test_record": rec((name, "l128")),
            "l512_test_record": rec((name, "l512")),
            "delta_point": float(rec((name, "l512")) - rec((name, "l128"))),
            "delta_ci95": ci95(vec),
            "beta": {r: beta[(name, r)] for r in RADII},
            "val_record": {r: val_rec[(name, r)] for r in RADII},
            "epochs": dict(epochs),
        }
    dmat = np.stack([mat[:, pos[(n, "l512")]] - mat[:, pos[(n, "l128")]] for n, _ in seeds], axis=1)
    mean_vec = dmat.mean(axis=1)
    mean_point = float(np.mean(deltas))
    n_pairs, n_cl = int(test_pd["n_pairs"]), int(test_pd["n_cl"])

    # pre-registered subgroups (same definitions as eval_radius_depth)
    man = E.load_manifest(Path(args.manifest))
    sec = (man["n_frames"].astype(np.float64) / 100.0).to_dict()
    ids = test_pd["ids"]
    la = np.asarray([sec[int(b)] for b in ids[test_pd["ia"]]], np.float64)
    lb = np.asarray([sec[int(b)] for b in ids[test_pd["ib"]]], np.float64)
    both_le500 = (la <= 500.0) & (lb <= 500.0)
    subgroup_defs = {
        "S_long_mix": both_le500 & (np.maximum(la, lb) >= 300.0),
        "S_le500": both_le500,
    }
    subgroups = {}
    for gname, mask in subgroup_defs.items():
        if int(mask.sum()) == 0:
            subgroups[gname] = {"n_pairs": 0}
            continue
        cl_sub = test_pd["cl"][mask]
        _u, inv = np.unique(cl_sub, return_inverse=True)
        n_sub = int(len(np.unique(cl_sub)))
        w_sub = test_pd["w"][mask].astype(np.float64)
        order2 = [(n, r) for n, _ in seeds for r in RADII]
        sums2 = []
        for k in order2:
            loss = E.loss_values(sc[(k[0], k[1], "test")].reindex(test_ids).to_numpy(np.float64),
                                 beta[k], test_pd)
            sums2.append(E.sums_from_loss(loss[mask], w_sub, inv.astype(np.int64), n_sub))
        m2 = E.bootstrap_records(sums2, n_sub, args.reps, f"sub:{gname}", args.seed)
        p2 = {k: i for i, k in enumerate(order2)}
        d2 = np.stack([m2[:, p2[(n, "l512")]] - m2[:, p2[(n, "l128")]] for n, _ in seeds], axis=1)
        subgroups[gname] = {
            "n_pairs": int(mask.sum()),
            "n_players": int(n_sub),
            "per_seed_delta": {n: float(E.record_of(sums2[p2[(n, "l512")]]) -
                                         E.record_of(sums2[p2[(n, "l128")]])) for n, _ in seeds},
            "mean_delta_point": float(np.mean([E.record_of(sums2[p2[(n, "l512")]]) -
                                               E.record_of(sums2[p2[(n, "l128")]]) for n, _ in seeds])),
            "mean_delta_ci95": ci95(d2.mean(axis=1)),
        }

    signs = [d < 0 for d in deltas]
    out = {
        "schema": "dcr.e1a_seed_aggregate.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "arm": args.arm,
        "epochs": epochs,
        "seeds": {n: str(root) for n, root in seeds},
        "common": {"test_pairs": n_pairs, "test_clusters": n_cl,
                   "test_charts": int(test_pd["n_charts"]),
                   "val_pairs": int(val_pd["n_pairs"])},
        "per_seed": per_seed,
        "mean_delta_point": mean_point,
        "mean_delta_ci95": ci95(mean_vec),
        "seeds_same_sign_negative": bool(all(signs)),
        "g1": {
            "all_seeds_negative": bool(all(signs)),
            "mean_at_most_minus_0.002": bool(mean_point <= -0.002),
            "ci_upper_below_zero": bool(ci95(mean_vec)[1] < 0.0),
        },
        "subgroups": subgroups,
        "protocol": {
            "beta": "per-seed/radius val-fit, frozen on test",
            "bootstrap": f"player_id_base cluster bootstrap {args.reps} reps, shared indices across seeds",
            "delta": "l512 - l128 (negative => wide window better)",
            "decision_scale": 0.002,
        },
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("per_seed", "mean_delta_point", "mean_delta_ci95",
                                         "seeds_same_sign_negative", "g1")}, indent=1))
    print("[done]", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
