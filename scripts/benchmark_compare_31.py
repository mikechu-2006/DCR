#!/usr/bin/env python3
"""Comparators under the same 3-train / 1-val / 1-test rotations.

Only the linear map (4) is fitted, on the val fold; test is untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))

from benchmark_refit_readout import _met, boot  # noqa: E402

PUBLISHED = ("Sunny", "Daniel", "XDC1", "Koishi", "Azusa", "ISOR",
             "Roxy", "Companella", "Mixed", "P1h")


def main() -> int:
    man = pd.read_parquet("data/processed/benchmark_manifest.parquet")
    mp = pd.read_parquet("data/processed/benchmark_d2v_map.parquet")[["row_id", "d2v_id"]]
    man = man.merge(mp, on="row_id", how="left")
    sig = pd.read_parquet("data/processed/benchmark_signals.parquet")[
        ["row_id", "sunny_star", "msd_overall"]].rename(
        columns={"sunny_star": "sunny", "msd_overall": "msd"})
    man = man.merge(sig, on="row_id", how="left")
    y = man["expected"].astype(float).to_numpy()

    from benchmark_calibrate_eval import make_folds
    # chart order must match the window cache: use d2v order for folds is irrelevant,
    # folds only depend on chart_group/expected/family, so use manifest order.
    strata, splitter = make_folds(man, n_splits=5, seed=0)
    fold = np.full(len(man), -1, dtype=int)
    for k, (_, te) in enumerate(splitter.split(y.reshape(-1, 1), strata,
                                                groups=man["chart_group"])):
        fold[te] = k
    man["fold"] = fold

    scores = {}
    for key in ("F180_L", "RM_L", "D2V_A20D_P"):
        p = Path("results/benchmark/pred") / f"{key}.parquet"
        pr = pd.read_parquet(p)[["row_id", "d_m"]].rename(columns={"d_m": key})
        man = man.merge(pr, on="row_id", how="left")
        scores[key] = man[key].to_numpy(float)
    scores["sunny_star"] = man["sunny"].to_numpy(float)
    scores["msd_overall"] = man["msd"].to_numpy(float)

    for name in PUBLISHED:
        fp = Path(".cache/benchmark/VSRG-DanEstimation-Benchmark/results") / f"{name}.csv"
        if not fp.exists():
            continue
        raw = pd.read_csv(fp, dtype=str, keep_default_na=False)
        raw["row_id"] = [f"b{i:04d}" for i in range(len(raw))]
        got = pd.to_numeric(raw["got"], errors="coerce")
        s = pd.Series(np.nan, index=man.index)
        pos = {r: i for i, r in enumerate(man["row_id"].tolist())}
        for rid, g in zip(raw["row_id"], got):
            if np.isfinite(g) and rid in pos:
                s.iloc[pos[rid]] = float(g)
        scores[name] = s.to_numpy(float)

    rows = []
    for name, x in scores.items():
        ok = np.isfinite(x)
        pred = np.full(len(man), np.nan)
        for r in range(5):
            te = (fold == r)
            va = (fold == (r + 1) % 5) & ok
            tt = te & ok
            A = np.c_[np.ones(va.sum()), x[va]]
            coef, *_ = np.linalg.lstsq(A, y[va], rcond=None)
            pred[tt] = coef[0] + coef[1] * x[tt]
        good = np.isfinite(pred)
        m = _met(y[good], pred[good])
        b = boot(y[good], pred[good], man["chart_group"].to_numpy()[good], 1000, 0)
        rows.append({"method": name, "coverage": float(ok.mean()), **m, **b})
    df = pd.DataFrame(rows).sort_values("mae")
    Path("results/benchmark/eval_refit_head_31").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/benchmark/eval_refit_head_31/comparators_31.csv", index=False)
    print(df[["method", "coverage", "mae", "rmse", "r2", "spearman"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
