#!/usr/bin/env python
"""Quick robustness diagnostics for the E1a three-seed reversal.

Per seed and radius: A (linear) test record, B per-readout-seed and ensemble test
records, deltas L512-L128 with beta fit on val and frozen on test.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import eval_radius_depth as E
from fit_core_readout import fit_beta

R = ROOT / "results/s512l_attention_radius_20261205"
roots = {"s0": R / "matrix_ep05", "s1": R / "matrix/s1", "s2": R / "matrix/s2"}
epoch = "ep05"
split_df = pd.read_parquet(ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)

def load(root, radius, arm, variant, split):
    p = root / radius / epoch / arm / variant / f"scores_{split}.parquet"
    if not p.exists():
        return None
    return E.load_scores(p)

ids_val = None; ids_test = None
for seed, root in roots.items():
    for radius in ("l128", "l512"):
        sv = load(root, radius, "B", "ensemble", "val")
        ids_val = set(sv.index) if ids_val is None else ids_val & set(sv.index)
        st = load(root, radius, "B", "ensemble", "test")
        ids_test = set(st.index) if ids_test is None else ids_test & set(st.index)
val_ids = sorted(ids_val); test_ids = sorted(ids_test)
val_pd = E.build_pairs(split_df, "val", val_ids, 0, "diag")
test_pd = E.build_pairs(split_df, "test", test_ids, 0, "diag")

def records(root, radius, arm, variant):
    xv = load(root, radius, arm, variant, "val")
    xt = load(root, radius, arm, variant, "test")
    if xv is None or xt is None:
        return None
    xv = xv.reindex(val_ids).to_numpy(np.float64)
    xt = xt.reindex(test_ids).to_numpy(np.float64)
    beta, _ = fit_beta(xv, val_pd["ia"], val_pd["ib"], val_pd["y"], val_pd["w"])
    rv = E.record_of(E.sums_from_loss(E.loss_values(xv, beta, val_pd), val_pd["w"], val_pd["cl"], val_pd["n_cl"]))
    rt = E.record_of(E.sums_from_loss(E.loss_values(xt, beta, test_pd), test_pd["w"], test_pd["cl"], test_pd["n_cl"]))
    return rv, rt, beta

print("seed arm variant val_record test_record beta delta512_minus_128")
for seed, root in roots.items():
    for radius in ("l128", "l512"):
        for arm, variant in (("A", ""), ("B", "s00"), ("B", "s01"), ("B", "s02"), ("B", "ensemble")):
            vdir = "A" if arm == "A" else f"B/{variant}"
            p = root / radius / epoch / vdir / f"scores_test.parquet"
            if not p.exists():
                continue
            # A is stored without variant dir; B has variant subdir
            key = (arm, variant)
            r = records(root, radius, arm, variant) if arm == "B" else None
            if arm == "A":
                xv = E.load_scores(root / radius / epoch / "A" / "scores_val.parquet").reindex(val_ids).to_numpy(np.float64)
                xt = E.load_scores(root / radius / epoch / "A" / "scores_test.parquet").reindex(test_ids).to_numpy(np.float64)
                beta, _ = fit_beta(xv, val_pd["ia"], val_pd["ib"], val_pd["y"], val_pd["w"])
                rv = E.record_of(E.sums_from_loss(E.loss_values(xv, beta, val_pd), val_pd["w"], val_pd["cl"], val_pd["n_cl"]))
                rt = E.record_of(E.sums_from_loss(E.loss_values(xt, beta, test_pd), test_pd["w"], test_pd["cl"], test_pd["n_cl"]))
                r = (rv, rt, beta)
            print(seed, radius, arm, variant, f"{r[0]:.6f}", f"{r[1]:.6f}", f"{r[2]:.4f}")
print()
print("deltas (l512 - l128):")
for seed, root in roots.items():
    for arm, variant in (("A", ""), ("B", "s00"), ("B", "s01"), ("B", "s02"), ("B", "ensemble")):
        vals = {}
        for radius in ("l128", "l512"):
            if arm == "A":
                xv = E.load_scores(root / radius / epoch / "A" / "scores_val.parquet").reindex(val_ids).to_numpy(np.float64)
                xt = E.load_scores(root / radius / epoch / "A" / "scores_test.parquet").reindex(test_ids).to_numpy(np.float64)
                beta, _ = fit_beta(xv, val_pd["ia"], val_pd["ib"], val_pd["y"], val_pd["w"])
                rv = E.record_of(E.sums_from_loss(E.loss_values(xv, beta, val_pd), val_pd["w"], val_pd["cl"], val_pd["n_cl"]))
                rt = E.record_of(E.sums_from_loss(E.loss_values(xt, beta, test_pd), test_pd["w"], test_pd["cl"], test_pd["n_cl"]))
            else:
                r = records(root, radius, "B", variant)
                rv, rt = r[0], r[1]
            vals[radius] = (rv, rt)
        print(seed, arm, variant, "val_delta=%.6f test_delta=%.6f" % (
            vals["l512"][0] - vals["l128"][0], vals["l512"][1] - vals["l128"][1]))
