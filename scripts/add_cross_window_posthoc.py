#!/usr/bin/env python
"""Post-hoc ext5 control for the hierarchical arms (plan section 2).

Plan section 2 recommends a B + post-hoc ext5 control so that B vs D can be
compared under the *same* post-hoc integration.  The published D_ext5 row

    d = w_D * z(D) + w_msd * z(msd) + w_sunny * z(sunny) + w_log_n * z(log_n)
        + w_log_len * z(log_len) + w_od * z(OD)

fits the weights by pairwise BT NLL on the val split (408,315 comparisons,
L2 = 1e-3) and freezes them for test.  This script refits that exact stack on
several base scores in ONE pass, so every base sees

  * the same val pair sample (drawn once), and
  * the same ext5 definitions / z-score recipe as scripts/add_external_arms.py
    (imported, not copied),

which makes the base-vs-base comparison under post-hoc calibration as tight as
possible.  The D refit doubles as a self-check: it must land on the published
D_ext5 pair NLL (0.56195) up to pair-sampling noise.

Example:
    python scripts/add_cross_window_posthoc.py \
        --base-scores results/unified/full_p4_s1/scores_cw.parquet \
        --split-table data/processed/step1_h4c_s1.parquet \
        --bases D,B --names D_ext5_refit,B_posthoc_ext5 \
        --out results/unified/full_p4_s1/scores_cw_ext.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from add_external_arms import EXTSETS, fit_bt, load_ext, sample_pairs, zscore_fit  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-scores", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_s1.parquet")
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--signals", type=Path,
                    default=ROOT / "data/processed/rank_signals_1k.parquet")
    ap.add_argument("--meta", type=Path,
                    default=ROOT / "data/processed/beatmap_meta_full.csv")
    ap.add_argument("--bases", default="D,B",
                    help="comma list of base score columns to stack ext5 on")
    ap.add_argument("--names", default="D_ext5_refit,B_posthoc_ext5",
                    help="comma list of output column names (same length)")
    ap.add_argument("--ext-set", default="ext5", choices=sorted(EXTSETS))
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    bases = [b for b in args.bases.split(",") if b]
    names = [n for n in args.names.split(",") if n]
    if len(bases) != len(names):
        raise SystemExit("--bases and --names must have the same length")
    feats = EXTSETS[args.ext_set]
    rng = np.random.default_rng(args.seed)

    scores = pd.read_parquet(args.base_scores)
    charts = scores["beatmap_id"].to_numpy(np.int64)
    pos = {int(b): i for i, b in enumerate(charts)}
    ext = load_ext(scores, args.signals, args.meta)
    ename = list(ext.columns)
    E = ext[ename].to_numpy(np.float64)
    print("[posthoc] charts=%d bases=%s ext=%s" % (len(scores), bases, feats), flush=True)

    split = pd.read_parquet(args.split_table,
                            columns=["player_id", "beatmap_id", "loss", "split"])
    split = split[split["beatmap_id"].isin(pos)].copy()
    split["row"] = split["beatmap_id"].map(pos).astype(np.int64)
    calib = split[split["split"] == args.calib_split]
    if calib.empty:
        raise SystemExit("empty calibration split %r" % args.calib_split)

    out = {}
    fit_meta = {}
    pairs = None
    for base_col, name in zip(bases, names):
        if base_col not in scores.columns:
            raise SystemExit("missing base column %r" % base_col)
        base = scores[base_col].to_numpy(np.float64)
        X = np.column_stack([base] + [E[:, ename.index(f)] for f in feats])
        ok = np.isfinite(X).all(1)
        keep = calib["row"].map(lambda r: bool(ok[r])).to_numpy()
        cal = calib[keep]
        rows = np.unique(cal["row"].to_numpy())
        Z, mu, sd = zscore_fit(X, rows)
        if pairs is None:
            # One pair sample for every base: the sample depends only on the
            # calibration rows and their losses, never on the base scores.
            groups = [np.asarray(g) for g in
                      cal.groupby("player_id", sort=False).indices.values()]
            pairs = sample_pairs(cal["row"].to_numpy(np.int64),
                                 cal["loss"].to_numpy(np.float64),
                                 groups, args.fit_pairs, rng)
            ia, ib, y, total = pairs
            print("[posthoc] val pairs sampled=%d of %d, charts=%d"
                  % (y.size, total, len(rows)), flush=True)
        ia, ib, y, _ = pairs
        w, tr = fit_bt(Z, ia, ib, y, args.lam)
        d = (Z @ w.astype(np.float32)).astype(np.float64)
        out[name] = np.where(ok & np.isfinite(d), d, np.nan)
        fit_meta[name] = {
            "kind": "posthoc_stack", "base": base_col,
            "features": [base_col] + feats, "beta_weights": w.tolist(),
            "zscore_mu": mu.tolist(), "zscore_sd": sd.tolist(),
            "fit_nll": float(tr), "fit_comparisons": int(y.size),
            "fit_charts": int(len(rows)), "fit_split": args.calib_split,
            "lam": float(args.lam),
        }
        print("[posthoc] %-18s n=%d fit_nll=%.5f w=%s"
              % (name, y.size, tr, np.round(w, 3)), flush=True)

    for name, v in out.items():
        scores[name] = v
    dest = Path(args.out) if args.out else args.base_scores
    scores.to_parquet(dest, index=False)
    meta_path = dest.with_suffix(".external.json")
    meta_path.write_text(json.dumps({
        "fits": fit_meta, "base_scores": str(args.base_scores),
        "calib_split": args.calib_split,
        "feature_definitions": {
            "msd": "msd_overall", "sunny": "sunny_star",
            "log_n": "log(1+n_notes)", "od": "od (0-10)",
            "log_len": "log(hit_length seconds)"},
        "note": ("all fits use pairwise BT NLL + L2=1e-3 on one shared val pair "
                 "sample; test rows never used; this is a post-hoc control, the "
                 "B encoder is not retrained"),
        "builder": "scripts/add_cross_window_posthoc.py",
    }, indent=2) + "\n")
    print("[posthoc] wrote %s and %s" % (dest, meta_path), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
