#!/usr/bin/env python
"""VSRG Dan benchmark evaluation with linear calibration only.

The benchmark is used as an external difficulty-ordering test.  We deliberately
do not use isotonic calibration here: a single linear map
expected ~ a + b * d_m is the strongest post-hoc calibration we allow.
Raw Spearman/Kendall are also reported because they are invariant to any
monotone calibration.

5-fold chart-group OOF: the linear map is fitted on 4 folds and applied to the
held-out fold, so every predicted Dan is out-of-fold.  MAE 95% CI is a
chart-group bootstrap.

Usage:
    python scripts/benchmark_linear_eval.py \
        --runs F180_L --out-dir results/benchmark/eval_f180_linear
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_calibrate_eval import (  # noqa: E402
    fit_external_oof, fit_oof, make_folds, mae, metrics, per_group,
)


def bootstrap_linear(df: pd.DataFrame, pred: np.ndarray, n_boot: int,
                     seed: int) -> dict:
    """Chart-group bootstrap for MAE and Spearman of a calibrated prediction."""
    rng = np.random.default_rng(seed)
    groups = df["chart_group"].astype(str).to_numpy()
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    y = df["expected"].to_numpy(dtype=float)
    mae_v, rho_v = [], []
    for _ in range(max(1, n_boot)):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        mae_v.append(mae(y[idx], pred[idx]))
        r = spearmanr(y[idx], pred[idx]).statistic
        if np.isfinite(r):
            rho_v.append(float(r))
    return {
        "mae_ci_lo": float(np.percentile(mae_v, 2.5)),
        "mae_ci_hi": float(np.percentile(mae_v, 97.5)),
        "spearman_ci_lo": float(np.percentile(rho_v, 2.5)) if rho_v else None,
        "spearman_ci_hi": float(np.percentile(rho_v, 97.5)) if rho_v else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", default="results/benchmark/pred")
    ap.add_argument("--manifest", default="data/processed/benchmark_manifest.parquet")
    ap.add_argument("--signals", default="data/processed/benchmark_signals.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs", default="F180_L")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    run_keys = [s.strip() for s in args.runs.split(",") if s.strip()]
    if not run_keys:
        raise SystemExit("--runs is empty")
    manifest = pd.read_parquet(args.manifest)
    signals = pd.read_parquet(args.signals)

    frames = []
    for key in run_keys:
        path = Path(args.pred_dir) / f"{key}.parquet"
        if not path.exists():
            raise SystemExit(f"missing prediction {path}")
        frames.append(pd.read_parquet(path)[["row_id", "d_m"]].rename(columns={"d_m": key}))
    preds = frames[0]
    for f in frames[1:]:
        preds = preds.merge(f, on="row_id", how="inner")
    df = manifest.merge(signals, on="row_id", how="left", suffixes=("", "_sig"))
    df = df.merge(preds, on="row_id", how="inner")
    print(f"[data] {len(df)} benchmark rows with {len(run_keys)} run(s)", flush=True)

    for col in ("sunny_star", "msd_overall"):
        if df[col].isna().any():
            raise SystemExit(f"{col} has {int(df[col].isna().sum())} missing rows")

    strata, splitter = make_folds(df, n_splits=args.folds, seed=args.seed)
    folds = np.full(len(df), -1, dtype=int)
    for k, (_, te) in enumerate(splitter.split(
            df[run_keys].to_numpy(), strata, groups=df["chart_group"])):
        folds[te] = k
    if (folds < 0).any():
        raise SystemExit("fold assignment incomplete")
    print("[folds] " + str(pd.Series(folds).value_counts().sort_index().to_dict()),
          flush=True)

    results = {}
    for key in run_keys:
        raw = metrics(df["expected"], df[key])
        lin = fit_oof(df, key, "linear", folds, splitter, strata)
        rec = metrics(df["expected"], lin)
        rec.update(bootstrap_linear(df, lin, args.bootstrap, args.seed))
        rec["raw_spearman"] = raw["spearman"]
        rec["raw_kendall"] = raw["kendall"]
        results[key] = {"linear": rec, "raw": raw}
        df[f"{key}_linear"] = lin

    # external baselines with the same linear map
    for name, col in (("sunny_linear", "sunny_star"), ("msd_linear", "msd_overall")):
        p = fit_oof(df, col, "linear", folds, splitter, strata)
        rec = metrics(df["expected"], p)
        rec.update(bootstrap_linear(df, p, args.bootstrap, args.seed))
        results[name] = rec
        df[name] = p
    p_ext = fit_external_oof(df, ["sunny_star", "msd_overall"], folds, splitter, strata)
    rec = metrics(df["expected"], p_ext)
    rec.update(bootstrap_linear(df, p_ext, args.bootstrap, args.seed))
    results["sunny_msd_linear"] = rec
    df["sunny_msd_linear"] = p_ext

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "oof.parquet", index=False)
    (out_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    for key in run_keys:
        for rec in per_group(df, "family", f"{key}_linear"):
            rec["run"] = key
            rows.append(rec)
    pd.DataFrame(rows).to_csv(out_dir / "per_group.csv", index=False)

    lines = [
        "# VSRG Dan benchmark — 5-fold chart-group LOCV, linear calibration only",
        "",
        "Calibration: expected ~ a + b * d_m, fitted on 4 folds, applied out-of-fold.",
        "No isotonic calibration is used.",
        "",
        "| method | n | MAE | RMSE | bias | Spearman | Kendall | MAE 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key in run_keys:
        r = results[key]["linear"]
        lines.append(
            f"| {key} linear | {r['n']} | {r['mae']:.4f} | {r['rmse']:.4f} | "
            f"{r['bias']:+.4f} | {r['spearman']:.4f} | {r['kendall']:.4f} | "
            f"[{r['mae_ci_lo']:.4f}, {r['mae_ci_hi']:.4f}] |")
    for name in ("sunny_linear", "msd_linear", "sunny_msd_linear"):
        r = results[name]
        lines.append(
            f"| {name} | {r['n']} | {r['mae']:.4f} | {r['rmse']:.4f} | "
            f"{r['bias']:+.4f} | {r['spearman']:.4f} | {r['kendall']:.4f} | "
            f"[{r['mae_ci_lo']:.4f}, {r['mae_ci_hi']:.4f}] |")
    lines += ["", "Raw (uncalibrated) difficulty ordering:", ""]
    for key in run_keys:
        r = results[key]["raw"]
        lines.append(f"- **{key}**: Spearman {r['spearman']:.4f}, Kendall {r['kendall']:.4f}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[done] {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
