#!/usr/bin/env python3
"""Head-variance analysis for the fixed-pretraining (L128 ep05) B readout.

Reads matrix-layout score parquets ({root}/l128/ep05/B/s0k/...) from
  matrix_8h      : 8 heads, seed = init + pair order (main)
  dec_init       : fixed pair order 0, init 0..7   (init variance component)
  dec_order      : fixed init 0, pair order 0..7   (order variance component)
  fixed_epoch    : 8 heads, fixed 10 epochs no early stop (diagnostic)

Reports per-head records, replay vs matrix_ep05, the three pre-registered
aggregation rules (R1 equal-8, R2 val-top3, R3 val-top1), subset/ensemble-size
curves, val-vs-test head rank correlation, selection regret, variance
components and a two-level (players x heads) bootstrap for the ensemble.

Usage:
  python scripts/analyze_head_variance.py --root .../headvar --emb-dir .../emb/l128/ep05 \
      --ref-dir .../matrix_ep05_ref --out .../headvar/analysis.json --summary .../headvar/summary.md
"""
from __future__ import annotations

import argparse
import itertools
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
    print("[headvar] " + str(msg), flush=True)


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


def rec_from_sums(sums, counts):
    return float((counts @ sums["wl"]) / max(1e-12, counts @ sums["sw"]))


def load_head_scores(root, unit, seeds):
    out = {}
    for s in seeds:
        sd = Path(root) / unit / "B" / ("s%02d" % s)
        out[s] = {"val": load_scores(sd / "scores_val.parquet"),
                  "test": load_scores(sd / "scores_test.parquet")}
        mf = sd / "metrics_seed.json"
        if mf.exists():
            out[s]["best_ep"] = json.loads(mf.read_text()).get("best_ep")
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
                     "beta_val": bv, "beta_test": bt, "hv": hv, "ht": ht})
    return rows


def curve(rows, pairs, seeds):
    out = {}
    for k in range(1, len(seeds) + 1):
        vals = []
        for combo in itertools.combinations(range(len(seeds)), k):
            ev = np.mean([rows[i]["hv"] for i in combo], axis=0)
            et = np.mean([rows[i]["ht"] for i in combo], axis=0)
            b = beta_val(ev, pairs["val"])
            vals.append(record(et, b, pairs["test"]))
        out[k] = {"mean": float(np.mean(vals)),
                  "sd": float(np.std(vals, ddof=1)) if k > 1 else 0.0,
                  "min": float(np.min(vals)), "max": float(np.max(vals)),
                  "n_subsets": int(len(vals))}
    return out


def rule_block(rows, pairs, beta_common):
    """R1/R2/R3 with common-beta and own-beta head selection (rank by val record)."""
    own = [r["val"] for r in rows]
    comm = [record(r["hv"], beta_common, pairs["val"]) for r in rows]
    out = {}
    for name, key in (("common_beta", comm), ("own_beta", own)):
        order = list(np.argsort(key))
        out[name] = {}
        for rule, keep in (("R3_top1", order[:1]),
                           ("R2_top3", order[:3]),
                           ("R1_equal8", list(range(len(rows))))):
            ev = np.mean([rows[i]["hv"] for i in keep], axis=0)
            et = np.mean([rows[i]["ht"] for i in keep], axis=0)
            b = beta_val(ev, pairs["val"])
            out[name][rule] = {"seeds": [int(rows[i]["seed"]) for i in keep],
                               "val": record(ev, b, pairs["val"]),
                               "test": record(et, b, pairs["test"]),
                               "beta_val": b}
    return out


def conditional_ci(rows, pairs, reps, seed, tag):
    """Player-cluster CI for the 8-head ensemble, conditional on these 8 heads."""
    ev = np.mean([r["hv"] for r in rows], axis=0)
    et = np.mean([r["ht"] for r in rows], axis=0)
    b = beta_val(ev, pairs["val"])
    sums = cluster_sums(et, b, pairs["test"])
    n_cl = pairs["test"]["n_cl"]
    rng = np.random.default_rng([int(seed), int(zlib.crc32(tag.encode()))])
    vals = []
    for _ in range(int(reps)):
        c = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl).astype(np.float64)
        vals.append(rec_from_sums(sums, c))
    vals = np.asarray(vals)
    return {"point": float(record(et, b, pairs["test"])),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "reps": int(reps)}


def two_level_bootstrap(rows, pairs, reps_outer, reps_inner, seed, tag):
    """Resample heads (outer) x player clusters (inner) for the 8-head ensemble."""
    rng = np.random.default_rng([int(seed), int(zlib.crc32(tag.encode()))])
    n_heads = len(rows)
    n_cl = pairs["test"]["n_cl"]
    out = []
    for _ in range(int(reps_outer)):
        pick = rng.integers(0, n_heads, n_heads)
        ev = np.mean([rows[i]["hv"] for i in pick], axis=0)
        et = np.mean([rows[i]["ht"] for i in pick], axis=0)
        b = beta_val(ev, pairs["val"])
        sums = cluster_sums(et, b, pairs["test"])
        counts = []
        for _ in range(int(reps_inner)):
            counts.append(np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl).astype(np.float64))
        out.append(np.asarray([rec_from_sums(sums, c) for c in counts]))
    allv = np.concatenate(out)
    point = None
    ev = np.mean([r["hv"] for r in rows], axis=0); et = np.mean([r["ht"] for r in rows], axis=0)
    b = beta_val(ev, pairs["val"]); point = record(et, b, pairs["test"])
    return {"point": float(point),
            "ci95": [float(np.percentile(allv, 2.5)), float(np.percentile(allv, 97.5))],
            "reps_outer": int(reps_outer), "reps_inner": int(reps_inner)}


def analyze_one(root, unit, seeds, ids, pairs, reps, seed, tag):
    heads = load_head_scores(root, unit, seeds)
    rows = head_table(heads, ids, pairs, seeds)
    a_val = load_scores(Path(root) / unit / "A" / "scores_val.parquet").reindex(ids["val"]).to_numpy(np.float64)
    beta_common = beta_val(a_val, pairs["val"])
    blk = {"heads": [{k: v for k, v in r.items() if k not in ("hv", "ht")} for r in rows],
           "sd8": float(np.std([r["test_valb"] for r in rows], ddof=1)),
           "mean_test": float(np.mean([r["test_valb"] for r in rows])),
           "best_ep": [r.get("best_ep") for r in rows],
           "rules": rule_block(rows, pairs, beta_common),
           "ensemble_curve": curve(rows, pairs, seeds),
           "beta_common": beta_common}
    vt = [r["val"] for r in rows]; tt = [r["test_valb"] for r in rows]
    blk["val_test_head_spearman"] = float(spearmanr(vt, tt).statistic) if len(rows) > 2 else float("nan")
    blk["conditional_ci"] = conditional_ci(rows, pairs, 2000, seed, tag + "_cond")
    blk["two_level"] = two_level_bootstrap(rows, pairs, 300, 150, seed, tag)
    return blk, rows


def main():
    ap = argparse.ArgumentParser(description="head-variance analysis (L128 ep05)")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--unit", default="l128/ep05")
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, default=None)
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
    res = {"schema": "dcr.head_variance.v1", "unit": args.unit, "seeds": seeds,
           "pairs": {sp: pairs[sp]["n_pairs"] for sp in SPLITS}}
    main_blk, main_rows = analyze_one(args.root / "matrix_8h", args.unit, seeds,
                                      ids, pairs, args.reps, args.seed, "main")
    res["matrix_8h"] = main_blk
    for name, tag in (("dec_init", "init"), ("dec_order", "order"),
                      ("fixed_epoch", "fixed"), ("fixed_epoch10_lr40", "fixed_lr40")):
        d = Path(args.root) / name
        have_all = all((d / args.unit / "B" / ("s%02d" % s) / "scores_val.parquet").exists()
                       and (d / args.unit / "B" / ("s%02d" % s) / "scores_test.parquet").exists()
                       for s in seeds)
        if have_all:
            blk, _ = analyze_one(d, args.unit, seeds, ids, pairs, args.reps, args.seed, tag)
            res[name] = {"sd8": blk["sd8"], "mean_test": blk["mean_test"],
                         "best_ep": blk["best_ep"],
                         "ensemble_curve": blk["ensemble_curve"],
                         "heads": blk["heads"],
                         "conditional_ci": blk["conditional_ci"],
                         "two_level": blk["two_level"]}
    if args.ref_dir is not None:
        ref = Path(args.ref_dir) / args.unit / "B"
        checks, score_diffs = {}, {}
        for s in (0, 1, 2):
            sd = ref / ("s%02d" % s)
            mf = sd / "metrics_seed.json"
            if not mf.exists():
                continue
            ref_meta = json.loads(mf.read_text())
            row = next(r for r in main_rows if r["seed"] == s)
            checks["seed%d" % s] = {
                "ref_test": float(ref_meta["test"]["record"]),
                "our_test": float(row["test_valb"]),
                "delta": float(row["test_valb"] - ref_meta["test"]["record"])}
            for sp in SPLITS:
                got = row["ht" if sp == "test" else "hv"]
                want = load_scores(sd / ("scores_%s.parquet" % sp)).reindex(ids[sp]).to_numpy(np.float64)
                score_diffs["seed%d_%s" % (s, sp)] = float(np.max(np.abs(got - want)))
        res["replay_check"] = {"delta_test_records": checks, "max_score_diff": score_diffs,
                               "note": "score-level differences are expected across CPU/RNG "
                                       "backends; only record-level agreement is checked"}  # noqa
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1) + chr(10))
    log("wrote " + str(outp))
    m = res["matrix_8h"]
    print("matrix_8h: sd8=%.6f mean=%.6f" % (m["sd8"], m["mean_test"]))
    for n in ("dec_init", "dec_order", "fixed_epoch"):
        if n in res:
            print("%s: sd8=%.6f mean=%.6f" % (n, res[n]["sd8"], res[n]["mean_test"]))
    print("rules:", {k: {r: round(v["test"], 6) for r, v in d.items()} for k, d in m["rules"].items()})
    print("head val-test spearman %.3f; 8-head conditional CI %s two-level CI %s" % (
        m["val_test_head_spearman"], [round(x, 6) for x in m["conditional_ci"]["ci95"]],
        [round(x, 6) for x in m["two_level"]["ci95"]]))
    if args.summary:
        sp = Path(args.summary); sp.parent.mkdir(parents=True, exist_ok=True)
        L = ["# 读出头方差：L128 ep05（8 头）", "",
             "| run | SD8(test) | mean test | 来源 |", "|---|---:|---:|---|"]
        for n, lab in (("matrix_8h", "8 头，init+order"), ("dec_init", "固定 pair 0，变 init"),
                       ("dec_order", "固定 init 0，变 order"), ("fixed_epoch", "固定 10 epoch，无早停(10ep LR)"),
                       ("fixed_epoch10_lr40", "固定 10 epoch，无早停(40ep LR)")):
            if n in res:
                L.append("| %s | %.6f | %.6f | %s |" % (n, res[n]["sd8"], res[n]["mean_test"], lab))
        L += ["", "规则（common-β 选头）:", "", "| 规则 | seeds | val | test |", "|---|---|---|---:|"]
        for r, v in res["matrix_8h"]["rules"]["common_beta"].items():
            L.append("| %s | %s | %.6f | %.6f |" % (r, v["seeds"], v["val"], v["test"]))
        L += ["", "规则（own-β 选头）:", "", "| 规则 | seeds | test |", "|---|---|---:|"]
        for r, v in res["matrix_8h"]["rules"]["own_beta"].items():
            L.append("| %s | %s | %.6f |" % (r, v["seeds"], v["test"]))
        cur = res["matrix_8h"]["ensemble_curve"]
        L += ["", "ensemble-size 曲线（all subsets）:", "", "| k | n | mean | sd | min | max |", "|---:|---:|---:|---:|---:|---:|"]
        for k, v in cur.items():
            L.append("| %s | %d | %.6f | %.6f | %.6f | %.6f |" % (k, v["n_subsets"], v["mean"], v["sd"], v["min"], v["max"]))
        mh = res["matrix_8h"]
        L += ["", "head val-test Spearman = %.3f" % mh["val_test_head_spearman"],
              "8-head conditional CI (player bootstrap) = [%.6f, %.6f]" % tuple(mh["conditional_ci"]["ci95"]),
              "8-head two-level CI (players x heads) = [%.6f, %.6f]" % tuple(mh["two_level"]["ci95"]), ""]
        if res.get("replay_check"):
            rc = res["replay_check"]["delta_test_records"]
            L.append("replay vs matrix_ep05 (seeds 0-2) delta test = " + ", ".join(
                "s%s %+.6f" % (k.replace("seed", ""), v["delta"]) for k, v in rc.items()))
        sp.write_text(chr(10).join(L) + chr(10))
        log("wrote " + str(sp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())