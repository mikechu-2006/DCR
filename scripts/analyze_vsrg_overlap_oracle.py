#!/usr/bin/env python3
"""VSRG benchmark x DCR player behaviour, rate-matched overlap: oracle vs human Dan.

The DCR play table keeps only CL plays (`MOD_WHITELIST = "CL"`, DT/NC/HT are
rejected), so every behaviour row is a **rate 1.0** play.  A benchmark row whose
`rate` is not 1.0 therefore labels a chart that nobody in our data actually
played; those rows must be dropped before correlating labels with behaviour.

This script:
  1. keeps benchmark rows with rate == 1.0 whose bid is in the pairbest data;
  2. optionally keeps only rows whose `.osu` md5 matches the local cache
     (i.e. the label refers to exactly the file the players played);
  3. fits an unconstrained Bradley-Terry model on within-player-segment pairs of
     those charts -- the NLL-optimal ("oracle") ranking of the behaviour data;
  4. correlates that ranking with the human `expected` Dan, and with Sunny /
     MinaCalc on the same charts.

Usage:
  python scripts/analyze_vsrg_overlap_oracle.py \
      --pairbest data/processed/step1_full_pairbest.parquet \
      --out-dir results/vsrg_overlap_oracle
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr

BENCH_MANIFEST = "data/processed/benchmark_manifest.parquet"
BENCH_SIGNALS = "data/processed/benchmark_signals.parquet"
OSU_CACHE = "data/osu_cache"


def build_pairs(df: pd.DataFrame, chart_ids: np.ndarray):
    """Within-segment chart pairs; z=+1 when the first chart is the easier one."""
    pos = {int(c): i for i, c in enumerate(chart_ids)}
    I, J, Z = [], [], []
    n_ties = 0
    for _, g in df.groupby("seg", sort=False):
        if len(g) < 2:
            continue
        c = np.fromiter((pos[int(x)] for x in g.beatmap_id), dtype=np.int32)
        lo = g.loss.to_numpy()
        ii, jj = np.triu_indices(len(g), 1)
        d = lo[ii] - lo[jj]
        z = -np.sign(d)
        n_ties += int((z == 0).sum())
        keep = z != 0
        I.append(c[ii[keep]]); J.append(c[jj[keep]]); Z.append(z[keep])
    if not I:
        raise SystemExit("no pairs on this chart set")
    return (np.concatenate(I).astype(np.int64),
            np.concatenate(J).astype(np.int64),
            np.concatenate(Z).astype(np.float64),
            n_ties)


def fit_bt(n: int, I, J, Z, lam: float = 1e-4):
    def fg(b):
        delta = b[J] - b[I]
        zd = Z * delta
        loss = float(np.sum(np.logaddexp(0.0, -zd)) + lam * np.sum(b * b))
        p = 0.5 * (1.0 - np.tanh(0.5 * zd))
        coef = -Z * p
        g = np.bincount(J, weights=coef, minlength=n) - np.bincount(I, weights=coef, minlength=n)
        g += 2.0 * lam * b
        return loss, g

    res = minimize(fg, np.zeros(n), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "gtol": 1e-12, "ftol": 1e-14})
    b = res.x - res.x.mean()
    nll = float(np.mean(np.logaddexp(0.0, -(Z * (b[J] - b[I])))))
    return b, nll, res


def boot_ci(x, y, n_boot=4000, seed=0):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    r = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        r[k] = spearmanr(x[idx], y[idx]).statistic if len(np.unique(x[idx])) > 2 else np.nan
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return rho, float(lo), float(hi)


def md5_flag(bid: int, expected_md5: str) -> str:
    p = os.path.join(OSU_CACHE, f"{bid}.osu")
    if not os.path.exists(p):
        return "cache_missing"
    with open(p, "rb") as f:
        return "match" if hashlib.md5(f.read()).hexdigest() == expected_md5 else "md5_mismatch"


def analyse(ids: np.ndarray, pb: pd.DataFrame, bm: pd.DataFrame, n_boot: int) -> dict:
    sub = pb[pb.beatmap_id.isin(ids)].copy()
    I, J, Z, n_ties = build_pairs(sub, ids)
    b, nll, res = fit_bt(len(ids), I, J, Z)

    rng = np.random.default_rng(0)
    players = sub.player_id_base.unique(); rng.shuffle(players)
    half = set(players[: len(players) // 2])
    ma = sub.player_id_base.isin(half).to_numpy()
    Ia, Ja, Za, _ = build_pairs(sub[ma], ids)
    Ib, Jb, Zb, _ = build_pairs(sub[~ma], ids)
    ba, _, _ = fit_bt(len(ids), Ia, Ja, Za)
    bb, _, _ = fit_bt(len(ids), Ib, Jb, Zb)
    nll_oof = float(np.mean(np.logaddexp(0.0, -(Za * (bb[Ja] - bb[Ia])))))
    rel = float(spearmanr(ba, bb).statistic)

    return {"b": b, "ba": ba, "bb": bb, "nll": nll, "nll_oof": nll_oof, "rel": rel,
            "pairs": int(len(I)), "ties": int(n_ties), "rows": int(len(sub)),
            "players": int(sub.player_id_base.nunique()),
            "segments": int(sub.seg.nunique()), "converged": bool(res.success)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairbest", default="data/processed/step1_full_pairbest.parquet")
    ap.add_argument("--out-dir", default="results/vsrg_overlap_oracle")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--atol", type=float, default=1e-9)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    bm = pd.read_parquet(BENCH_MANIFEST)
    bm["bid_i"] = pd.to_numeric(bm["bid"], errors="coerce")
    bm = bm[bm["bid_i"].notna()].copy()
    bm["bid_i"] = bm["bid_i"].astype("int64")

    pb = pd.read_parquet(args.pairbest,
                         columns=["beatmap_id", "player_id_base", "player_seg", "loss"])
    pb["seg"] = pb.player_id_base.astype(str) + "_" + pb.player_seg.astype(str)
    played = set(pb.beatmap_id.unique())

    # ---- rate-matched candidate rows -------------------------------------
    cand = bm[np.isclose(bm["rate"], 1.0, atol=args.atol) & bm["bid_i"].isin(played)].copy()
    cand["md5"] = [md5_flag(int(r.bid_i), r.osu_md5) for r in cand.itertuples()]
    strict = cand[cand["md5"] == "match"].copy()

    rate1_ids = cand["bid_i"].to_numpy()
    strict_ids = strict["bid_i"].to_numpy()

    a1 = analyse(rate1_ids, pb, bm, args.n_boot)
    a2 = analyse(strict_ids, pb, bm, args.n_boot)

    sig = pd.read_parquet(BENCH_SIGNALS, columns=["row_id", "sunny_star", "msd_overall"])
    lab = cand.merge(sig, on="row_id", how="left").set_index("bid_i")

    def block(ids, a):
        x = lab.loc[ids]
        exp = x["expected"].to_numpy()
        b = a["b"]
        rows = {}
        for name, v in (("expected", exp), ("sunny_star", x["sunny_star"].to_numpy()),
                        ("msd_overall", x["msd_overall"].to_numpy())):
            rho, lo, hi = boot_ci(b, v, n_boot=args.n_boot, seed=1)
            rows[name] = {"n": int(len(ids)), "spearman": rho,
                          "spearman_lo": lo, "spearman_hi": hi,
                          "pearson": float(pearsonr(b, v).statistic)}
        ref = {}
        for name in ("sunny_star", "msd_overall"):
            rho, lo, hi = boot_ci(x[name].to_numpy(), exp, n_boot=args.n_boot, seed=2)
            ref[name] = {"spearman": rho, "spearman_lo": lo, "spearman_hi": hi}
        return {"oracle_vs": rows, "fixed_vs_expected": ref,
                "label_sd": float(np.std(exp)),
                "nll": a["nll"], "nll_out_of_player": a["nll_oof"],
                "split_half_reliability": a["rel"], "pairs": a["pairs"],
                "rows": a["rows"], "players": a["players"], "segments": a["segments"]}

    r1 = block(rate1_ids, a1)
    r2 = block(strict_ids, a2)

    summary = {
        "pairbest": args.pairbest,
        "rate_policy": "behaviour data is CL-only (rate 1.0); labels restricted to rate == 1.0",
        "overlap": {
            "played_benchmark_bids": int(len(played & set(bm["bid_i"]))),
            "rate1_rows": int(len(cand)),
            "rate1_md5_match": int((cand["md5"] == "match").sum()),
            "rate1_md5_mismatch": int((cand["md5"] == "md5_mismatch").sum()),
            "rate1_cache_missing": int((cand["md5"] == "cache_missing").sum()),
            "rate1_md5_breakdown": cand["md5"].value_counts().to_dict(),
        },
        "rate1_n39": r1,
        "rate1_md5_verified": r2,
        "dropped_small_rate_offsets": int(
            (np.isclose(bm["rate"], 1.0, atol=1e-6) & (bm["rate"] != 1.0)).sum()),
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    pd.DataFrame({"beatmap_id": strict_ids, "b_oracle": a2["b"],
                  "b_half_a": a2["ba"], "b_half_b": a2["bb"],
                  "expected": lab.loc[strict_ids, "expected"].to_numpy(),
                  "sunny_star": lab.loc[strict_ids, "sunny_star"].to_numpy(),
                  "msd_overall": lab.loc[strict_ids, "msd_overall"].to_numpy()}
                 ).to_csv(out / "charts.csv", index=False)
    pd.DataFrame({"beatmap_id": rate1_ids, "b_oracle": a1["b"],
                  "expected": lab.loc[rate1_ids, "expected"].to_numpy(),
                  "sunny_star": lab.loc[rate1_ids, "sunny_star"].to_numpy(),
                  "msd_overall": lab.loc[rate1_ids, "msd_overall"].to_numpy(),
                  "md5": cand.set_index("bid_i").loc[rate1_ids, "md5"].to_numpy()}
                 ).to_csv(out / "charts_rate1.csv", index=False)

    def md_table(title, r):
        L = [f"### {title}", "",
             f"- charts **{r['oracle_vs']['expected']['n']}**, rows {r['rows']}, "
             f"players {r['players']}, segments {r['segments']}, pairs {r['pairs']:,}",
             f"- **oracle in-sample NLL {r['nll']:.4f}** (out-of-player {r['nll_out_of_player']:.4f}); "
             f"split-half reliability {r['split_half_reliability']:.3f}; label sd {r['label_sd']:.2f}", "",
             "| vs | Spearman | 95% CI | Pearson |", "|---|---:|---|---:|"]
        for k, v in r["oracle_vs"].items():
            L.append(f"| {k} | **{v['spearman']:.3f}** | [{v['spearman_lo']:.3f}, {v['spearman_hi']:.3f}] | {v['pearson']:.3f} |")
        L += ["", "| fixed signal vs expected | Spearman | 95% CI |", "|---|---:|---|"]
        for k, v in r["fixed_vs_expected"].items():
            L.append(f"| {k} | {v['spearman']:.3f} | [{v['spearman_lo']:.3f}, {v['spearman_hi']:.3f}] |")
        return L

    lines = ["# VSRG benchmark x DCR behaviour, rate-matched overlap", "",
             f"pairbest: `{args.pairbest}`", "",
             "Play table keeps **CL only** (DT/NC/HT rejected) => every play is rate 1.0, "
             "so only benchmark rows with `rate == 1.0` may be compared.", "",
             f"- played benchmark bids: {summary['overlap']['played_benchmark_bids']}",
             f"- rate == 1.0 rows on those bids: {summary['overlap']['rate1_rows']}"]
    lines += md_table("rate == 1.0 (n = %d)" % r1["oracle_vs"]["expected"]["n"], r1)
    lines += [""] + md_table("rate == 1.0 and osu md5 matches local cache (n = %d)"
                             % r2["oracle_vs"]["expected"]["n"], r2)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
