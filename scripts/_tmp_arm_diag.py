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
ARMS = ("A", "B", "D3", "D3z")

def load(root, radius, arm, split):
    if arm == "A":
        p = root / radius / epoch / "A" / f"scores_{split}.parquet"
    else:
        p = root / radius / epoch / arm / "ensemble" / f"scores_{split}.parquet"
    if not p.exists():
        return None
    return E.load_scores(p)

split_df = pd.read_parquet(ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)
val_sets = []; test_sets = []
for seed, root in roots.items():
    for radius in ("l128", "l512"):
        for arm in ARMS:
            sv = load(root, radius, arm, "val"); st = load(root, radius, arm, "test")
            if sv is None or st is None: continue
            val_sets.append(set(sv.index)); test_sets.append(set(st.index))
val_ids = sorted(set.intersection(*val_sets)); test_ids = sorted(set.intersection(*test_sets))
val_pd = E.build_pairs(split_df, "val", val_ids, 0, "armdiag")
test_pd = E.build_pairs(split_df, "test", test_ids, 0, "armdiag")

# betas + test sums per (seed, radius, arm)
beta = {}; sums = {}
for seed, root in roots.items():
    for radius in ("l128", "l512"):
        for arm in ARMS:
            xv = load(root, radius, arm, "val"); xt = load(root, radius, arm, "test")
            if xv is None or xt is None: continue
            xv = xv.reindex(val_ids).to_numpy(np.float64); xt = xt.reindex(test_ids).to_numpy(np.float64)
            b, _ = fit_beta(xv, val_pd["ia"], val_pd["ib"], val_pd["y"], val_pd["w"])
            beta[(seed, radius, arm)] = float(b)
            sums[(seed, radius, arm)] = E.sums_from_loss(E.loss_values(xt, b, test_pd), test_pd["w"], test_pd["cl"], test_pd["n_cl"])

def ci(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

for arm in ARMS:
    keys = [(s, r, arm) for s in roots for r in ("l128", "l512") if (s, r, arm) in sums]
    if len(keys) < 2: continue
    mat = E.bootstrap_records([sums[k] for k in keys], test_pd["n_cl"], 2000, "armdiag:" + arm, 0)
    pos = {k: i for i, k in enumerate(keys)}
    per = {}
    for s in roots:
        if (s, "l128", arm) not in sums: continue
        d = mat[:, pos[(s, "l512", arm)]] - mat[:, pos[(s, "l128", arm)]]
        per[s] = (float(E.record_of(sums[(s, "l512", arm)]) - E.record_of(sums[(s, "l128", arm)])), ci(d))
    dmat = np.stack([mat[:, pos[(s, "l512", arm)]] - mat[:, pos[(s, "l128", arm)]] for s in per], axis=1)
    print(arm, "per-seed:", {s: (round(v[0], 5), [round(x, 5) for x in v[1]]) for s, v in per.items()},
          "| mean:", round(float(dmat.mean()), 5), [round(x, 5) for x in ci(dmat.mean(axis=1))])
