#!/usr/bin/env python3
"""E3/E4 analysis: record NLL, player-cluster paired bootstrap, pre-registered
subgroups, seed variability and the E3 positive-control / diagnostics summary.

Reuses eval_radius_depth pair construction and bootstrap helpers so the numbers
are directly comparable to the earlier radius readout matrix.

  python scripts/analyze_e3_e4.py --matrix-root results/e3_e4/matrix_l512_ep08 \
      --e4-out results/e3_e4/e4 --e3-out results/e3_e4/e3 \
      --split-table data/processed/... --manifest data/processed/full_chart_segments.parquet \
      --out results/e3_e4/analysis.json --summary results/e3_e4/summary.md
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

import eval_radius_depth as E  # noqa: E402
from fit_core_readout import fit_beta  # noqa: E402

SPLITS = ("val", "test")


def log(msg):
    print("[analysis] " + str(msg), flush=True)


def ci95(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def load_arm_scores(path_val, path_test):
    return {sp: E.load_scores(p) for sp, p in zip(SPLITS, (path_val, path_test))}


def fit_betas(scores, pairs, arms):
    out = {}
    for a in arms:
        xv = scores[a]["val"].reindex(pairs["val"]["ids"]).to_numpy(np.float64)
        b, _ = fit_beta(xv, pairs["val"]["ia"], pairs["val"]["ib"],
                        pairs["val"]["y"], pairs["val"]["w"])
        out[a] = float(b)
    return out


def boot_delta(pairs, split, scores, betas, ref, arms, reps, seed, tag, mask=None):
    """Point records and paired bootstrap deltas vs ref on one pair set."""
    ids = pairs[split]["ids"]
    tab = pairs[split]
    if mask is None:
        mask = np.ones(len(tab["y"]), dtype=bool)
    if not mask.any():
        return None
    cl_all = tab["cl"]
    _u, inv = np.unique(cl_all[mask], return_inverse=True)
    n_cl = int(inv.max()) + 1
    w = tab["w"][mask].astype(np.float64)
    keys = [ref] + [a for a in arms if a != ref]
    sums = {}
    for k in keys:
        x = scores[k][split].reindex(ids).to_numpy(np.float64)
        loss = E.loss_values(x, betas[k], tab)[mask]
        sums[k] = E.sums_from_loss(loss, w, inv.astype(np.int64), n_cl)
    recmat = E.bootstrap_records([sums[k] for k in keys], n_cl, reps,
                                 tag + ":" + split, seed)
    recs = {k: E.record_of(sums[k]) for k in keys}
    out = {"n_pairs": int(mask.sum()), "n_clusters": int(len(np.unique(cl_all[mask]))),
           "records": {k: float(recs[k]) for k in keys}, "contrasts": {},
           "betas": {k: float(betas[k]) for k in keys}}
    ri = keys.index(ref)
    for a in keys[1:]:
        ai = keys.index(a)
        vec = recmat[:, ai] - recmat[:, ri]
        out["contrasts"][a + "_minus_" + ref] = {
            "point": float(recs[a] - recs[ref]),
            "ci95": ci95(vec),
            "bootstrap_mean": float(np.nanmean(vec)),
        }
    return out


def subgroup_masks(pairs, split, man_full_blocks, man_sec):
    tab = pairs[split]
    ia, ib = tab["ia"], tab["ib"]
    ids = tab["ids"]
    a_id = ids[ia]
    b_id = ids[ib]
    sa = np.asarray([man_sec.get(int(x), np.nan) for x in a_id], np.float64)
    sb = np.asarray([man_sec.get(int(x), np.nan) for x in b_id], np.float64)
    fa = np.asarray([man_full_blocks.get(int(x), 0) for x in a_id], np.int64)
    fb = np.asarray([man_full_blocks.get(int(x), 0) for x in b_id], np.int64)
    return {
        "all": np.ones(len(tab["y"]), dtype=bool),
        "S_internal4": (fa >= 4) & (fb >= 4),
        "S_both_300_500": (sa >= 300) & (sa <= 500) & (sb >= 300) & (sb <= 500),
        "S_le120": (sa <= 120) & (sb <= 120),
    }


def e4_analysis(args, pairs, man_full_blocks, man_sec):
    mroot = Path(args.matrix_root)
    unit = mroot / args.unit
    out = {"unit": args.unit, "arms": {}, "contrasts": {}, "subgroups": {}}
    scores = {}
    scores["B"] = load_arm_scores(unit / "B" / "ensemble" / "scores_val.parquet",
                                  unit / "B" / "ensemble" / "scores_test.parquet")
    e4 = Path(args.e4_out)
    arm_dirs = {}
    if e4.exists():
        for d in sorted(p for p in e4.iterdir() if p.is_dir()):
            ens = d / "ensemble" / "scores_val.parquet"
            if ens.exists():
                arm_dirs[d.name] = d
    for arm, d in arm_dirs.items():
        scores[arm] = load_arm_scores(d / "ensemble" / "scores_val.parquet",
                                      d / "ensemble" / "scores_test.parquet")
    arms = [a for a in arm_dirs if a not in ("B",)]
    out["arms"] = list(arms)
    split_df = pd.read_parquet(args.split_table)
    split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)
    common = {split: None for split in SPLITS}
    for s in scores.values():
        for split in SPLITS:
            ids = set(int(x) for x in s[split].index)
            common[split] = ids if common[split] is None else (common[split] & ids)
    for split in SPLITS:
        pairs[split] = E.build_pairs(split_df, split, common[split], 0, "e4")
    betas = fit_betas(scores, pairs, ["B"] + arms)
    out["betas"] = betas
    rec = boot_delta(pairs, "test", scores, betas, "B", arms, args.reps, 0, "e4")
    out["overall"] = rec
    out["contrasts"]["vs_B"] = rec["contrasts"]
    mean_arm = "mean" if "mean" in arms else None
    if mean_arm:
        rec2 = boot_delta(pairs, "test", scores, betas, mean_arm,
                          [a for a in arms if a != mean_arm], args.reps, 0, "e4m")
        out["contrasts"]["vs_mean"] = rec2["contrasts"]
    # per-seed variability
    out["seeds"] = {}
    for arm, d in arm_dirs.items():
        per = []
        for sd in sorted(d.glob("s[0-9][0-9]")):
            mf = sd / "metrics_seed.json"
            if mf.exists():
                m = json.loads(mf.read_text())
                per.append({"seed": m.get("seed"), "best_ep": m.get("best_ep"),
                            "test_record": m.get("test", {}).get("metrics", {}).get("record")})
        out["seeds"][arm] = per
    # BD3 replay check written by the fitter
    chk = e4 / "bd3_replay_check.json" if e4.exists() else None
    out["bd3_replay_check"] = json.loads(chk.read_text()) if chk and chk.exists() else None
    chk = e4 / "bd3z_replay_check.json" if e4.exists() else None
    if chk and chk.exists():
        out["bd3z_replay_check"] = json.loads(chk.read_text())
    return out


def e3_analysis(args, pairs, man_full_blocks, man_sec):
    mroot = Path(args.matrix_root)
    unit = mroot / args.unit
    e3 = Path(args.e3_out)
    scores = {"B": load_arm_scores(unit / "B" / "ensemble" / "scores_val.parquet",
                                   unit / "B" / "ensemble" / "scores_test.parquet")}
    seed_arms = {}
    for arm in ("inv", "order"):
        for sd in sorted((e3 / arm).glob("s[0-9][0-9]")):
            tag = arm + "_" + sd.name
            vp, tp = sd / "scores_val.parquet", sd / "scores_test.parquet"
            if vp.exists() and tp.exists():
                seed_arms[tag] = load_arm_scores(vp, tp)
    for tag, s in seed_arms.items():
        scores[tag] = s
    arms = list(seed_arms)
    split_df = pd.read_parquet(args.split_table)
    split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)
    common = {split: None for split in SPLITS}
    for s in scores.values():
        for split in SPLITS:
            ids = set(int(x) for x in s[split].index)
            common[split] = ids if common[split] is None else (common[split] & ids)
    for split in SPLITS:
        pairs[split] = E.build_pairs(split_df, split, common[split], 0, "e3")
    betas = fit_betas(scores, pairs, ["B"] + arms)
    out = {"unit": args.unit, "betas": betas, "seeds": {}, "ensembles": {},
           "contrasts": {}, "subgroups": {}, "positive_control": {},
           "diagnostics": None}
    # implied ensemble (mean over the real seed heads)
    for arm in ("inv", "order"):
        tags = [a for a in arms if a.startswith(arm + "_")]
        if not tags:
            continue
        for split in SPLITS:
            ids_split = np.asarray(sorted(common[split]), np.int64)
            vals = [scores[t][split].reindex(ids_split).to_numpy(np.float64)
                    for t in tags]
            scores[arm + "_ens"] = scores.get(arm + "_ens", {})
            scores[arm + "_ens"][split] = pd.Series(np.mean(vals, axis=0),
                                                   index=ids_split)
    ens_arms = [a for a in ("inv_ens", "order_ens") if a in scores]
    betas_ens = fit_betas(scores, pairs, ["B"] + ens_arms)
    out["ensembles"] = boot_delta(pairs, "test", scores, betas_ens, "inv_ens",
                                  ["order_ens"], args.reps, 0, "e3ens")
    out["ensembles"]["order_minus_B"] = boot_delta(
        pairs, "test", scores, betas_ens, "B", ["order_ens"], args.reps, 0, "e3ensB")
    out["ensembles"]["inv_minus_B"] = boot_delta(
        pairs, "test", scores, betas_ens, "B", ["inv_ens"], args.reps, 0, "e3ensBinv")
    # paired per-seed contrast order_k - inv_k
    for k in sorted({t.split("_")[1] for t in arms}):
        ot, it = "order_" + k, "inv_" + k
        if ot not in scores or it not in scores:
            continue
        bt = {ot: betas[ot], it: betas[it]}
        r = boot_delta(pairs, "test", scores, bt, it, [ot], args.reps, 0, "e3seed")
        out["seeds"][k] = r
    # subgroups (only if both block info and scores ready)
    masks = subgroup_masks(pairs, "test", man_full_blocks, man_sec)
    for name, mask in masks.items():
        if int(mask.sum()) == 0:
            continue
        key = "order_ens_minus_inv_ens"
        r1 = boot_delta(pairs, "test", scores, betas_ens, "inv_ens",
                        ["order_ens"], args.reps, 0, "sg", mask=mask)
        r2 = boot_delta(pairs, "test", scores, betas_ens, "B",
                        ["order_ens"], args.reps, 0, "sgB", mask=mask)
        out["subgroups"][name] = {"n_pairs": int(mask.sum()),
                                   key: r1["contrasts"].get(key) if r1 else None,
                                   "order_ens_minus_B": (r2["contrasts"].get("order_ens_minus_B")
                                                         if r2 else None),
                                   "records": (r1["records"] if r1 else None)}
    pc = e3 / "positive_control"
    if pc.exists():
        for ad in sorted(p for p in pc.iterdir() if p.is_dir()):
            cf = ad / "curves.json"
            if cf.exists():
                cur = json.loads(cf.read_text())
                out["positive_control"][ad.name] = {
                    "final": cur[-1] if cur else None,
                    "best": min((c for c in cur), key=lambda c: c["val_nll"]) if cur else None,
                }
    dg = e3 / "diagnostics" / "diagnostics.json"
    if dg.exists():
        out["diagnostics"] = json.loads(dg.read_text())
    return out


def fmt_delta(d):
    if not d:
        return "—"
    return "%+.5f [%+.5f, %+.5f]" % (d["point"], d["ci95"][0], d["ci95"][1])


def g3_verdict(d):
    """Pre-registered G3 reading for the order - inv contrast.

    A "practical gain" means delta <= -0.002 (larger = worse), so the gain is
    excluded at 95% exactly when the CI lower bound is above -0.002.  This also
    covers the literal "CI inside +/-0.002" case; a positive point estimate with
    a wholly positive CI (our result) likewise excludes any 0.002 improvement.
    """
    if not d:
        return "no data"
    pt, lo, hi = d["point"], d["ci95"][0], d["ci95"][1]
    if pt < 0 and hi < 0:
        strong = " (CI upper <= -0.002: practical scale)" if hi <= -0.002 else ""
        return "positive: order adds signal on top of the frozen baseline" + strong
    if lo > -0.002:
        return ("practical increment excluded within this block input / training "
                "budget (point %+.5f, CI [%+.5f, %+.5f]): no evidence that order "
                "helps, and any >=0.002 improvement is ruled out" % (pt, lo, hi))
    return ("unresolved: CI still allows a -0.002 gain (CI [%+.5f, %+.5f]); do not "
            "claim order information nor its absence" % (lo, hi))


def render_summary(res):
    L = []
    L.append("# E3 / E4 results")
    L.append("")
    e4 = res.get("e4")
    if e4:
        L.append("## E4: 32 global tokens vs their mean (l512 ep08, frozen B base)")
        L.append("")
        L.append("| arm | test record | d vs B | d vs mean |")
        L.append("|---|---|---|---|")
        rec = e4["overall"]
        L.append("| B (frozen readout reference) | %.6f | — | — |" % rec["records"]["B"])
        for arm in e4["arms"]:
            r = rec["records"].get(arm)
            db = rec["contrasts"].get(arm + "_minus_B")
            dm = e4.get("contrasts", {}).get("vs_mean", {}).get(arm + "_minus_mean")
            L.append("| %s | %s | %s | %s |"
                     % (arm, "%.6f" % r if r is not None else "—",
                        fmt_delta(db), fmt_delta(dm)))
        L.append("")
        if e4.get("bd3_replay_check"):
            c = e4["bd3_replay_check"]
            L.append("BD3 replay check (mean arm vs matrix BD3): matrix %.6f, arm %.6f, delta %+.6f"
                     % (c["matrix_BD3_test"], c["mean_arm_test"], c["delta"]))
            L.append("")
        L.append("Per-seed test records:")
        for arm, per in e4.get("seeds", {}).items():
            L.append("- %s: %s" % (arm, ", ".join(
                "s%s=%.6f" % (p["seed"], p["test_record"]) for p in per
                if p.get("test_record") is not None)))
        L.append("")
    e3 = res.get("e3")
    if e3:
        L.append("## E3: true block order on top of frozen B")
        L.append("")
        ens = e3.get("ensembles") or {}
        if ens:
            L.append("| contrast | delta (record NLL) |")
            L.append("|---|---|")
            for key in ("order_ens_minus_inv_ens",):
                L.append("| %s | %s |" % (key, fmt_delta(ens["contrasts"].get(key))))
            ob = (ens.get("order_minus_B") or {}).get("contrasts", {}).get("order_ens_minus_B")
            L.append("| order_ens_minus_B | %s |" % fmt_delta(ob))
            L.append("")
            L.append("G3 verdict (order - inv): " + g3_verdict(
                ens["contrasts"].get("order_ens_minus_inv_ens")))
            L.append("")
        if e3.get("seeds"):
            L.append("Per-seed paired contrast (order_k - inv_k):")
            for k, r in e3["seeds"].items():
                d = r["contrasts"].get("order_" + k + "_minus_inv_" + k)
                L.append("- %s: %s" % (k, fmt_delta(d)))
            L.append("")
        if e3.get("subgroups"):
            L.append("Subgroups (test, ensemble heads):")
            L.append("| subgroup | n pairs | order-inv | order-B |")
            L.append("|---|---|---|---|")
            for name, g in e3["subgroups"].items():
                L.append("| %s | %d | %s | %s |"
                         % (name, g["n_pairs"], fmt_delta(g.get("order_ens_minus_inv_ens")),
                            fmt_delta(g.get("order_ens_minus_B"))))
            L.append("")
        if e3.get("positive_control"):
            L.append("Positive control (synthetic labels, lower NLL / higher acc is better):")
            L.append("| arm | best val NLL | final val acc |")
            L.append("|---|---|---|")
            for arm, pc in e3["positive_control"].items():
                best = pc.get("best") or {}
                fin = pc.get("final") or {}
                L.append("| %s | %s | %s |"
                         % (arm, "%.5f" % best.get("val_nll", float("nan")) if best else "—",
                            "%.4f" % fin.get("val_acc", float("nan")) if fin else "—"))
            L.append("")
        dg = e3.get("diagnostics")
        if dg:
            L.append("Shuffle diagnostics (mean over reps; record NLL delta vs unshuffled):")
            for arm, e in dg.get("arms", {}).items():
                sh = [v["delta"] for v in e.get("shuffle", {}).values()]
                gs = [v["delta"] for v in e.get("group_swap", {}).values()]
                L.append("- %s: shuffle %+.6f, group-swap %+.6f, invariance max|d|=%.2e"
                         % (arm, float(np.mean(sh)) if sh else float("nan"),
                            float(np.mean(gs)) if gs else float("nan"),
                            e.get("invariance_check", {}).get("max_abs_delta", float("nan"))))
            L.append("")
    L.append("---")
    L.append("Reminders: shuffle results are diagnostics, not a null distribution; E3 claims are")
    L.append("limited to the frozen-B / block-mean / 2-layer-transformer budget; E4 has 3 readout")
    L.append("seeds and one pretraining seed.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="E3/E4 analysis")
    ap.add_argument("--matrix-root", type=Path, required=True)
    ap.add_argument("--unit", default="l512/ep08")
    ap.add_argument("--e4-out", type=Path, default=None)
    ap.add_argument("--e3-out", type=Path, default=None)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.reps = int(args.reps)
    man_raw = pd.read_parquet(args.manifest)
    man_raw["nfull"] = man_raw["n_tokens"] // 1500
    per = man_raw.groupby("beatmap_id", sort=False).agg(
        n_frames=("n_frames", "max"), n_tokens=("n_tokens", "sum"),
        nfull=("nfull", "sum"))
    per.index = per.index.astype(np.int64)
    man_sec = (per["n_frames"].astype(np.float64) / 100.0).to_dict()
    man_full_blocks = per["nfull"].to_dict()
    res = {"generated": pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S"),
           "matrix_root": str(args.matrix_root), "unit": args.unit,
           "reps": args.reps}
    if args.e4_out is not None:
        res["e4"] = e4_analysis(args, {}, man_full_blocks, man_sec)
    if args.e3_out is not None:
        res["e3"] = e3_analysis(args, {}, man_full_blocks, man_sec)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str) + chr(10))
    log("wrote " + str(outp))
    if args.summary:
        sp = Path(args.summary)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(render_summary(res))
        log("wrote " + str(sp))
    for e4 in ([res["e4"]] if "e4" in res else []):
        rec = e4["overall"]
        for arm in e4["arms"]:
            print("E4 %-12s test=%.6f  d_B=%s  d_mean=%s"
                  % (arm, rec["records"][arm], fmt_delta(rec["contrasts"].get(arm + "_minus_B")),
                     fmt_delta(e4["contrasts"].get("vs_mean", {}).get(arm + "_minus_mean"))))
    if "e3" in res:
        ens = res["e3"].get("ensembles") or {}
        print("E3 order-inv:", fmt_delta(ens["contrasts"].get("order_ens_minus_inv_ens")),
              "| order-B:", fmt_delta((ens.get("order_minus_B") or {}).get(
                  "contrasts", {}).get("order_ens_minus_B")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())