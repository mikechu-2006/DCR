#!/usr/bin/env python3
"""Order-variance test: does swapping pool/MLP change the variance across inits?

Arms (same encoder, same A, same pairs, same 8 seeds):
  pool_mlp : s = w_A.zhat + f(zhat)                     (pool then MLP)
  mlp_pool : s = w_A.zhat + sum_i p_i g(L2(h_i)) / sum p_i   (MLP then pool)

Primary statistic: SD8 of per-head test record NLL (val-beta) under a fixed pair
order (D_init: pair seed 0, init seeds 0..7) and DeltaSD = SD(token) - SD(pool),
with a player_id_base cluster bootstrap (betas fixed from full val).

Usage:
  python scripts/analyze_order_variance.py --pool-dir .../order_var_pool \
      --token-dir .../order_var_token --emb-dir .../emb/l128/ep05 \
      --pool-comb-dir .../order_var_pool_comb --token-comb-dir .../order_var_token_comb \
      --split-table data/processed/... --out .../order_variance.json --summary .../order_variance.md
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, pair_arrays  # noqa: E402

SPLITS = ("val", "test")


def log(msg):
    print("[order-var] " + str(msg), flush=True)


def load_scores(path):
    d = pd.read_parquet(path)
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
    return {"ids": ids, "ia": ia, "ib": ib, "y": y, "w": w, "pp": pp,
            "cl": cl, "n_cl": int(len(uniq)), "n_pairs": int(len(y))}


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


def rec_from_sums(sums, counts):
    return float((counts @ sums["wl"]) / max(1e-12, counts @ sums["sw"]))


def load_heads(arm_dir, seeds):
    out = {}
    for s in seeds:
        sd = Path(arm_dir) / ("s%02d" % s)
        vp = sd / "scores_val.parquet"
        tp = sd / "scores_test.parquet"
        if not (vp.exists() and tp.exists()):
            raise SystemExit("missing scores in " + str(sd))
        out[s] = {"val": load_scores(vp), "test": load_scores(tp)}
        mf = sd / "metrics_seed.json"
        if mf.exists():
            m = json.loads(mf.read_text())
            out[s]["best_ep"] = m.get("best_ep")
    return out


def head_table(heads, ids, pairs, seeds):
    rows = []
    for s in seeds:
        hv = heads[s]["val"].reindex(ids["val"]).to_numpy(np.float64)
        ht = heads[s]["test"].reindex(ids["test"]).to_numpy(np.float64)
        bv = beta_val(hv, pairs["val"])
        bt = beta_val(ht, pairs["test"])
        rows.append({"seed": int(s), "best_ep": heads[s].get("best_ep"),
                     "val": record(hv, bv, pairs["val"]),
                     "test_valb": record(ht, bv, pairs["test"]),
                     "test_testb": record(ht, bt, pairs["test"]),
                     "beta_val": bv, "beta_test": bt,
                     "hv": hv, "ht": ht})
    return rows


def score_space_stats(rows):
    zs = []
    for r in rows:
        t = r["ht"]
        zs.append((t - t.mean()) / (t.std() + 1e-12))
    Z = np.stack(zs)
    spread = Z.std(axis=0, ddof=1)
    rhos = []
    for i in range(len(zs)):
        for j in range(i + 1, len(zs)):
            rhos.append(float(spearmanr(zs[i], zs[j]).statistic))
    return {"mean_rms_head_deviation": float(spread.mean()),
            "p95_rms_head_deviation": float(np.percentile(spread, 95)),
            "mean_pairwise_spearman": float(np.mean(rhos)),
            "min_pairwise_spearman": float(np.min(rhos))}


def ensemble_curve(rows, pairs, seeds):
    import itertools
    out = {}
    for k in range(1, len(seeds) + 1):
        vals = []
        for combo in itertools.combinations(range(len(seeds)), k):
            ev = np.mean([rows[i]["hv"] for i in combo], axis=0)
            et = np.mean([rows[i]["ht"] for i in combo], axis=0)
            b = beta_val(ev, pairs["val"])
            vals.append(record(et, b, pairs["test"]))
        out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if k > 1 else 0.0,
                  "min": float(np.min(vals)), "max": float(np.max(vals)),
                  "n_subsets": int(len(vals))}
    return out


def full_ens(rows):
    return np.mean([r["hv"] for r in rows], axis=0), np.mean([r["ht"] for r in rows], axis=0)


def ensemble_delta_bootstrap(rows_p, rows_t, pairs, reps, seed, tag):
    ev_p, et_p = full_ens(rows_p); ev_t, et_t = full_ens(rows_t)
    b_p = beta_val(ev_p, pairs["val"]); b_t = beta_val(ev_t, pairs["val"])
    sp = cluster_sums(et_p, b_p, pairs["test"]); st = cluster_sums(et_t, b_t, pairs["test"])
    n_cl = pairs["test"]["n_cl"]
    rng = np.random.default_rng([int(seed), int(zlib.crc32(tag.encode()))])
    d = []
    for _ in range(int(reps)):
        c = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl).astype(np.float64)
        d.append(rec_from_sums(st, c) - rec_from_sums(sp, c))
    d = np.asarray(d)
    return {"point": record(et_t, b_t, pairs["test"]) - record(et_p, b_p, pairs["test"]),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "pool_test": record(et_p, b_p, pairs["test"]),
            "token_test": record(et_t, b_t, pairs["test"]),
            "pool_beta": b_p, "token_beta": b_t}


def variance_bootstrap(rows_p, rows_t, pairs, reps, seed, tag="sd"):
    sums_p = [cluster_sums(r["ht"], r["beta_val"], pairs["test"]) for r in rows_p]
    sums_t = [cluster_sums(r["ht"], r["beta_val"], pairs["test"]) for r in rows_t]
    n_cl = pairs["test"]["n_cl"]
    rng = np.random.default_rng([int(seed), int(zlib.crc32(tag.encode()))])
    sd_p, sd_t, ds = [], [], []
    for _ in range(int(reps)):
        c = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl).astype(np.float64)
        rp = np.asarray([rec_from_sums(s, c) for s in sums_p])
        rt = np.asarray([rec_from_sums(s, c) for s in sums_t])
        a = float(np.std(rp, ddof=1)); b = float(np.std(rt, ddof=1))
        sd_p.append(a); sd_t.append(b); ds.append(b - a)
    ds = np.asarray(ds)
    return {"sd_pool": float(np.std([r["test_valb"] for r in rows_p], ddof=1)),
            "sd_token": float(np.std([r["test_valb"] for r in rows_t], ddof=1)),
            "delta_sd": float(np.std([r["test_valb"] for r in rows_t], ddof=1)
                              - np.std([r["test_valb"] for r in rows_p], ddof=1)),
            "delta_sd_ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
            "sd_pool_ci95": [float(np.percentile(sd_p, 2.5)), float(np.percentile(sd_p, 97.5))],
            "sd_token_ci95": [float(np.percentile(sd_t, 2.5)), float(np.percentile(sd_t, 97.5))],
            "note": "player-cluster bootstrap with head betas fixed from full val; "
                    "the 8-head SD itself has sampling noise ~SD/sqrt(2*(8-1))"}


def arm_block(arm_dir, ids, pairs, seeds, reps, seed):
    heads = load_heads(arm_dir, seeds)
    rows = head_table(heads, ids, pairs, seeds)
    return {"rows": rows, "score_space": score_space_stats(rows),
            "ensemble_curve": ensemble_curve(rows, pairs, seeds)}


def main():
    ap = argparse.ArgumentParser(description="order-variance analysis")
    ap.add_argument("--pool-dir", type=Path, required=True)
    ap.add_argument("--token-dir", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--pool-comb-dir", type=Path, default=None)
    ap.add_argument("--token-comb-dir", type=Path, default=None)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    ids = {}
    for sp in SPLITS:
        z = np.load(Path(args.emb_dir) / ("emb_%s.npz" % sp))
        ids[sp] = z["ids"].astype(np.int64)
    split_df = pd.read_parquet(args.split_table)
    split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)
    pairs = {sp: build_pairs(split_df, ids[sp], sp) for sp in SPLITS}
    log("pairs val=%d test=%d" % (pairs["val"]["n_pairs"], pairs["test"]["n_pairs"]))
    P = arm_block(Path(args.pool_dir) / "pool_mlp", ids, pairs, seeds, args.reps, args.seed)
    T = arm_block(Path(args.token_dir) / "mlp_pool", ids, pairs, seeds, args.reps, args.seed)
    res = {"schema": "dcr.order_variance.v1", "encoder": str(args.emb_dir),
           "seeds": seeds, "n_heads": len(seeds),
           "pool_mlp": {k: v for k, v in P.items() if k != "rows"},
           "mlp_pool": {k: v for k, v in T.items() if k != "rows"},
           "per_head": {
               "pool_mlp": [{k: v for k, v in r.items() if k not in ("hv", "ht")} for r in P["rows"]],
               "mlp_pool": [{k: v for k, v in r.items() if k not in ("hv", "ht")} for r in T["rows"]],
           },
           "variance_test": variance_bootstrap(P["rows"], T["rows"], pairs, args.reps, args.seed),
           "ensemble_delta_token_minus_pool": ensemble_delta_bootstrap(
               P["rows"], T["rows"], pairs, args.reps, args.seed, "ens")}
    if args.pool_comb_dir and args.token_comb_dir:
        Pc = arm_block(Path(args.pool_comb_dir) / "pool_mlp", ids, pairs, seeds, args.reps, args.seed)
        Tc = arm_block(Path(args.token_comb_dir) / "mlp_pool", ids, pairs, seeds, args.reps, args.seed)
        res["combined"] = {
            "pool_mlp": {k: v for k, v in Pc.items() if k != "rows"},
            "mlp_pool": {k: v for k, v in Tc.items() if k != "rows"},
            "variance_test": variance_bootstrap(Pc["rows"], Tc["rows"], pairs, args.reps, args.seed, "sd_comb"),
            "ensemble_delta_token_minus_pool": ensemble_delta_bootstrap(
                Pc["rows"], Tc["rows"], pairs, args.reps, args.seed, "ens_comb")}
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1) + chr(10))
    log("wrote " + str(outp))
    vt = res["variance_test"]
    print("SD pool %.6f token %.6f delta %+.6f [%+.6f, %+.6f]" % (
        vt["sd_pool"], vt["sd_token"], vt["delta_sd"], vt["delta_sd_ci95"][0], vt["delta_sd_ci95"][1]))
    ed = res["ensemble_delta_token_minus_pool"]
    print("8-head ensemble: pool %.6f token %.6f delta %+.6f [%+.6f, %+.6f]" % (
        ed["pool_test"], ed["token_test"], ed["point"], ed["ci95"][0], ed["ci95"][1]))
    if args.summary:
        sp = Path(args.summary); sp.parent.mkdir(parents=True, exist_ok=True)
        L = ["# 顺序 vs init 方差（L128 ep05）", "",
             "| arm | SD8(test record) | 95% CI | score-space RMS | mean Spearman |",
             "|---|---:|---|---:|---:|"]
        for name, blk in (("pool_mlp", res["pool_mlp"]), ("mlp_pool", res["mlp_pool"])):
            L.append("| %s | %.6f | [%.6f, %.6f] | %.4f | %.4f |" % (
                name, vt["sd_pool"] if name == "pool_mlp" else vt["sd_token"],
                (vt["sd_pool_ci95"] if name == "pool_mlp" else vt["sd_token_ci95"])[0],
                (vt["sd_pool_ci95"] if name == "pool_mlp" else vt["sd_token_ci95"])[1],
                blk["score_space"]["mean_rms_head_deviation"],
                blk["score_space"]["mean_pairwise_spearman"]))
        L += ["", "DeltaSD(token-pool) = %+.6f [%+.6f, %+.6f]" % (
                  vt["delta_sd"], vt["delta_sd_ci95"][0], vt["delta_sd_ci95"][1]), "",
              "8-head equal ensemble: pool %.6f, token %.6f, delta %+.6f [%+.6f, %+.6f]" % (
                  ed["pool_test"], ed["token_test"], ed["point"], ed["ci95"][0], ed["ci95"][1]), ""]
        sp.write_text(chr(10).join(L) + chr(10))
        log("wrote " + str(sp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())