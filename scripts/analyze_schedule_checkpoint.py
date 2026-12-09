#!/usr/bin/env python3
"""4-readout schedule x checkpoint analysis (L128 ep05).

Runs: sched_10ep, sched_40ep (both train exactly 10 epochs, patience 99).
Checkpoints: val_best (sNN/scores_*) and final_ep10 (sNN/final/scores_*).
Readouts: SD8 of per-head test record (val-beta), mean, 8-head ensemble.
Primary contrast: SD8(sched10, final) - SD8(sched40, final).
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, pair_arrays  # noqa: E402

SPLITS = ("val", "test")
RUNS = ("sched_10ep", "sched_40ep")
CKPTS = ("best", "final")


def load_scores(p):
    d = pd.read_parquet(p)
    return d.set_index("beatmap_id")["x"]


def build_pairs(split_df, ids, sp):
    cmap = {int(b): i for i, b in enumerate(ids)}
    sub = split_df[split_df.split == sp]
    sub = sub[sub.beatmap_id.isin(cmap)].reset_index(drop=True)
    ia, ib, y, w, pp = pair_arrays(sub, cmap, 0, 0)
    groups = [g for _, g in sub.groupby("player_id", sort=False)]
    base = [int(g["player_id_base"].iloc[0]) for g in groups]
    uniq = {b: i for i, b in enumerate(sorted(set(base)))}
    cl = np.asarray([uniq[b] for b in base], np.int64)[pp]
    return {"ia": ia, "ib": ib, "y": y, "w": w, "pp": pp, "cl": cl,
            "n_cl": int(len(uniq)), "n_pairs": int(len(y))}


def record(x, beta, pr):
    u = float(beta) * (x[pr["ib"]] - x[pr["ia"]])
    loss = np.logaddexp(0.0, u) - pr["y"].astype(np.float64) * u
    return float((pr["w"] * loss).sum() / pr["w"].sum())


def beta_val(x, pr):
    b, _ = fit_beta(x, pr["ia"], pr["ib"], pr["y"], pr["w"])
    return float(b)


def cluster_sums(x, beta, pr):
    u = float(beta) * (x[pr["ib"]] - x[pr["ia"]])
    loss = np.logaddexp(0.0, u) - pr["y"].astype(np.float64) * u
    return {"wl": np.bincount(pr["cl"], weights=pr["w"] * loss, minlength=pr["n_cl"]),
            "sw": np.bincount(pr["cl"], weights=pr["w"], minlength=pr["n_cl"])}


def rec_from_sums(s, c):
    return float((c @ s["wl"]) / max(1e-12, c @ s["sw"]))


def load_readout(root, run, ckpt, seeds, ids):
    heads, best_eps = [], []
    for s in seeds:
        sd = Path(root) / run / "l128/ep05/B" / ("s%02d" % s)
        base = sd if ckpt == "best" else sd / "final"
        got = {"val": load_scores(base / "scores_val.parquet"),
               "test": load_scores(base / "scores_test.parquet")}
        hv = got["val"].reindex(ids["val"]).to_numpy(np.float64)
        ht = got["test"].reindex(ids["test"]).to_numpy(np.float64)
        bv = beta_val(hv, PAIRS["val"])
        heads.append({"seed": int(s), "hv": hv, "ht": ht, "beta_val": bv,
                      "val": record(hv, bv, PAIRS["val"]),
                      "test": record(ht, bv, PAIRS["test"])})
        mf = sd / "metrics_seed.json"
        best_eps.append(json.loads(mf.read_text()).get("best_ep") if mf.exists() else None)
    return heads, best_eps


def summarize(heads, pairs):
    sd = float(np.std([h["test"] for h in heads], ddof=1))
    ev = np.mean([h["hv"] for h in heads], axis=0)
    et = np.mean([h["ht"] for h in heads], axis=0)
    b = beta_val(ev, pairs["val"])
    ens = record(et, b, pairs["test"])
    return {"sd8": sd, "mean_test": float(np.mean([h["test"] for h in heads])),
            "ensemble_test": ens, "ensemble_beta": b}


def bootstrap(block, reps, seed):
    """Cluster bootstrap: beta fixed per readout; returns sd8 and ensemble per resample."""
    keys = [(r, c) for r in RUNS for c in CKPTS]
    sums, ens_sums = {}, {}
    n_cl = PAIRS["test"]["n_cl"]
    for (run, ckpt) in keys:
        heads = block[run][ckpt]
        sums[(run, ckpt)] = [cluster_sums(h["ht"], h["beta_val"], PAIRS["test"]) for h in heads]
        ev = np.mean([h["hv"] for h in heads], axis=0)
        et = np.mean([h["ht"] for h in heads], axis=0)
        b_ens = beta_val(ev, PAIRS["val"])
        ens_sums[(run, ckpt)] = cluster_sums(et, b_ens, PAIRS["test"])
    rng = np.random.default_rng(int(seed))
    out = {k: {"sd": [], "ens": []} for k in keys}
    for _ in range(int(reps)):
        c = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl).astype(np.float64)
        for k in keys:
            heads = block[k[0]][k[1]]
            recs = np.asarray([rec_from_sums(s, c) for s in sums[k]])
            out[k]["sd"].append(float(np.std(recs, ddof=1)))
            out[k]["ens"].append(rec_from_sums(ens_sums[k], c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args()
    global PAIRS
    seeds = [int(x) for x in args.seeds.split(",")]
    ids = {}
    for sp in SPLITS:
        z = np.load(Path(args.emb_dir) / ("emb_%s.npz" % sp))
        ids[sp] = z["ids"].astype(np.int64)
    split_df = pd.read_parquet(args.split_table)
    split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)
    PAIRS = {sp: build_pairs(split_df, ids[sp], sp) for sp in SPLITS}
    block, best_eps = {}, {}
    for run in RUNS:
        block[run] = {}
        for ckpt in CKPTS:
            block[run][ckpt], best_eps[run] = load_readout(args.root, run, ckpt, seeds, ids)
    stats = {(r, c): summarize(block[r][c], PAIRS) for r in RUNS for c in CKPTS}
    boot = bootstrap(block, args.reps, 0)

    def ci(v):
        v = np.asarray(v, np.float64)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    contrasts = {}
    def add(name, a, b, metric):
        d = np.asarray(boot[a][metric]) - np.asarray(boot[b][metric])
        contrasts[name] = {"point": float(np.mean(d)), "ci95": ci(d)}
    add("sd_final_sched10_minus_sched40", ("sched_10ep", "final"), ("sched_40ep", "final"), "sd")
    add("sd_best_sched10_minus_sched40", ("sched_10ep", "best"), ("sched_40ep", "best"), "sd")
    add("sd_sched10_final_minus_best", ("sched_10ep", "final"), ("sched_10ep", "best"), "sd")
    add("sd_sched40_final_minus_best", ("sched_40ep", "final"), ("sched_40ep", "best"), "sd")
    add("ens_final_sched10_minus_sched40", ("sched_10ep", "final"), ("sched_40ep", "final"), "ens")
    add("ens_best_sched10_minus_sched40", ("sched_10ep", "best"), ("sched_40ep", "best"), "ens")
    res = {"schema": "dcr.schedule_checkpoint.v1", "seeds": seeds,
           "best_ep": best_eps,
           "stats": {f"{r}/{c}": stats[(r, c)] for r in RUNS for c in CKPTS},
           "contrasts": contrasts,
           "note": "primary = sd_final_sched10_minus_sched40; earlier fixed-epoch "
                   "archives scored val-best checkpoints (best_ep < 10 everywhere)"}
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1) + chr(10))
    print(json.dumps(res, indent=1))
    if args.summary:
        L = ["# 4 读数：退火日程 × checkpoint 选择（L128 ep05）", "",
             "| readout | SD8 | mean test | 8 头等权 test | best_ep |", "|---|---:|---:|---:|---|"]
        for r in RUNS:
            for c in CKPTS:
                st = stats[(r, c)]
                L.append("| %s/%s | %.6f | %.6f | %.6f | %s |" % (
                    r, c, st["sd8"], st["mean_test"], st["ensemble_test"], best_eps[r]))
        L += ["", "| contrast | point [95% CI] |", "|---|---|"]
        for k, v in contrasts.items():
            L.append("| %s | %+.6f [%+.6f, %+.6f] |" % (k, v["point"], v["ci95"][0], v["ci95"][1]))
        Path(args.summary).write_text(chr(10).join(L) + chr(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())