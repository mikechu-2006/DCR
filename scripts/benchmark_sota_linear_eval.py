#!/usr/bin/env python3
"""VSRG Dan benchmark: fixed180 SOTA + 5-fold linear-beta calibration.

Methods
-------
* D300K_P2   : frozen D300k encoder -> per-window ChartHead(p=2) -> note-weighted
               p=2 power mean (pure D of docs/fixed180_sota_reproduction.md)
* D300K_EXT5 : D300K_P2 + archived ext5 linear stack (val-fitted weights, frozen)
* RM_L / F180_L / D2V_A20D_P : existing DCR latent scores
* sunny_star / msd_overall : fixed signals
* published algorithms (Sunny, Daniel, XDC1, Koishi, ...) : native Dan outputs

Calibration
-----------
Primary: 5-fold chart-group OOF, linear expected ~ a + beta * score (OLS).
Secondary: raw (no calibration); only meaningful as an ordering metric (Spearman)
for latent scores, and as MAE for native-Dan outputs.

Folds are assigned once on the full 1,382 rows (family x expected-quantile strata,
groups = chart_group, seed 0) and shared by every method, so all methods are
compared on identical folds.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

# archived ext5 constants (docs/fixed180_sota_reproduction.md, p=2 step 280)
EXT5 = [
    ("D", 1.6254738407, 1.6587645707, 1.2033241047),
    ("msd", 15.0224957112, 6.1840085095, 0.2186305852),
    ("sunny", 3.7732327202, 1.4159567836, 0.4861218534),
    ("log_n", 6.9997770819, 0.8174433048, -0.5315166153),
    ("od", 7.5629103448, 0.7373996803, 0.1065602620),
    ("log_len", 4.8756400369, 0.5056297260, 0.3216517377),
]
PUBLISHED = ("Sunny", "Daniel", "XDC1", "Koishi", "Azusa", "ISOR",
             "Roxy", "Companella", "Mixed", "P1h")


# ------------------------------------------------------------------ windows
def load_windows(win_dir: Path):
    paths = sorted(win_dir.glob("win_bench*.npz"))
    if not paths:
        raise SystemExit(f"no win_bench*.npz under {win_dir}")
    us, ps, ids, ptr = [], [], [], [0]
    for p in paths:
        z = np.load(p)
        u = z["u"].astype(np.float32)
        w = z["p"].astype(np.float32)
        pi = z["ptr"].astype(np.int64)
        ci = z["chart_ids"].astype(np.int64)
        us.append(u); ps.append(w); ids.append(ci)
        ptr.extend((pi[1:] + ptr[-1]).tolist())
        print(f"[win] {p.name}: charts={len(ci)} windows={len(u)}", flush=True)
    return (np.concatenate(us), np.concatenate(ps),
            np.asarray(ptr, dtype=np.int64), np.concatenate(ids))


def chart_scores(dw, p, win_chart, power, nc):
    num = np.bincount(win_chart, weights=p * np.power(dw, power), minlength=nc)
    den = np.bincount(win_chart, weights=p, minlength=nc)
    cnt = np.bincount(win_chart, minlength=nc)
    den = np.where(den > 0, den, cnt)
    return np.power(num / np.maximum(den, 1e-9), 1.0 / power)


def score_windows(win_dir: Path, head_path: Path, power: float, threads: int) -> pd.DataFrame:
    import torch
    from step2_chart_encoder import ChartHead
    torch.set_num_threads(max(1, threads))
    ck = torch.load(head_path, map_location="cpu", weights_only=False)
    sd = ck["head"]
    dim = int(sd["net.0.weight"].shape[1])
    hid = int(sd["net.0.weight"].shape[0])
    head = ChartHead(dim, hid, 0.1)
    head.load_state_dict(sd, strict=True)
    head.eval()
    u, p, ptr, ids = load_windows(win_dir)
    nwin = np.diff(ptr)
    win_chart = np.repeat(np.arange(len(ids)), nwin)
    dw = []
    for k in range(0, len(u), 8192):
        with torch.no_grad():
            dw.append(head(torch.from_numpy(u[k:k + 8192])).clamp_min(0.0).numpy())
    dw = np.concatenate(dw)
    d = chart_scores(dw, p, win_chart, power, len(ids))
    return pd.DataFrame({"d2v_id": ids, "D": d})


# ------------------------------------------------------------------ features
def parse_osu(path: Path) -> dict:
    od = np.nan
    n_notes = 0
    end_ms = 0.0
    in_hit = False
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("["):
                in_hit = s == "[HitObjects]"
                continue
            if not in_hit:
                if s.startswith("OverallDifficulty:"):
                    try:
                        od = float(s.split(":", 1)[1])
                    except ValueError:
                        pass
                continue
            parts = s.split(",")
            if len(parts) < 5:
                continue
            n_notes += 1
            try:
                end = float(parts[2])
                if s.split(",")[3] and int(parts[3]) & 128:
                    end = float(parts[5].split(":")[0]) if len(parts) > 5 else end
            except (ValueError, IndexError):
                continue
            end_ms = max(end_ms, end)
    return {"od": od, "n_notes": n_notes, "log_len": np.log(max(end_ms, 1.0) / 1000.0)}


def feature_table(df: pd.DataFrame, osu_dir: Path, signals: pd.DataFrame) -> pd.DataFrame:
    map_df = pd.read_parquet(REPO / "data/processed/benchmark_d2v_map.parquet")
    m = dict(zip(map_df["row_id"], map_df["d2v_id"]))
    rows = []
    for rid, d2v in m.items():
        f = parse_osu(osu_dir / f"{int(d2v)}.osu")
        rows.append({"row_id": rid, **f})
    feats = pd.DataFrame(rows)
    out = df.merge(feats, on="row_id", how="left")
    sig = signals[["row_id", "sunny_star", "msd_overall"]].rename(
        columns={"sunny_star": "sunny", "msd_overall": "msd"})
    out = out.merge(sig, on="row_id", how="left")
    out["log_n"] = np.log1p(out["n_notes"].astype(float))
    return out


def apply_ext5(df: pd.DataFrame, d_col: str = "D300K_P2") -> np.ndarray:
    s = np.zeros(len(df), dtype=np.float64)
    for col, mu, sd, w in EXT5:
        src = d_col if col == "D" else col
        x = df[src].to_numpy(dtype=np.float64)
        s += w * (x - mu) / sd
    return s


# ------------------------------------------------------------------ metrics
def _met(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    rho = spearmanr(y, p).statistic if len(y) > 2 else np.nan
    tau = kendalltau(y, p).statistic if len(y) > 2 else np.nan
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "bias": float(np.mean(y - p)),
        "r2": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
        "spearman": float(rho) if np.isfinite(rho) else None,
        "kendall": float(tau) if np.isfinite(tau) else None,
    }


def boot(y, pred, groups, raw_pred, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    g = np.asarray(groups).astype(str)
    uniq = np.unique(g)
    idx_by = {k: np.flatnonzero(g == k) for k in uniq}
    mae_v, rho_v, rho_raw_v = [], [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[k] for k in pick])
        mae_v.append(float(np.mean(np.abs(y[idx] - pred[idx]))))
        r1 = spearmanr(y[idx], pred[idx]).statistic
        if np.isfinite(r1):
            rho_v.append(float(r1))
        r2 = spearmanr(y[idx], raw_pred[idx]).statistic
        if np.isfinite(r2):
            rho_raw_v.append(float(r2))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (None, None)
    a, b = q(mae_v); c, d = q(rho_v); e, f = q(rho_raw_v)
    return {"mae_ci_lo": a, "mae_ci_hi": b, "spearman_ci_lo": c,
            "spearman_ci_hi": d, "spearman_raw_ci_lo": e, "spearman_raw_ci_hi": f}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/processed/benchmark_manifest.parquet")
    ap.add_argument("--signals", default="data/processed/benchmark_signals.parquet")
    ap.add_argument("--pred-dir", default="results/benchmark/pred")
    ap.add_argument("--win-dir", default="results/benchmark/d300k_win")
    ap.add_argument("--head", default="results/unified/fixed180_a995_s1/d300k_lp/"
                                      "uniform_lr/runs/p2/head_p2.pt")
    ap.add_argument("--osu-dir", default="data/benchmark_d2v_osu")
    ap.add_argument("--benchmark", default=".cache/benchmark/VSRG-DanEstimation-Benchmark")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-windows", action="store_true",
                    help="skip D300k window scoring (use cached preds only)")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    man = pd.read_parquet(args.manifest)
    man["expected"] = man["expected"].astype(float)
    if not args.no_windows:
        d = score_windows(Path(args.win_dir), Path(args.head), 2.0, args.threads)
        d = d.merge(pd.read_parquet(REPO / "data/processed/benchmark_d2v_map.parquet")
                    [["row_id", "d2v_id"]], on="d2v_id", how="left")
        d[["row_id", "D"]].to_parquet(Path(args.pred_dir) / "D300K_P2.parquet", index=False)
        print(f"[D300k] scored {len(d)} charts", flush=True)

    df = feature_table(man, Path(args.osu_dir), pd.read_parquet(args.signals))
    df["D300K_P2"] = np.nan
    p = Path(args.pred_dir) / "D300K_P2.parquet"
    if p.exists():
        pr = pd.read_parquet(p)
        if "row_id" not in pr.columns and "d2v_id" in pr.columns:
            mp = pd.read_parquet(REPO / "data/processed/benchmark_d2v_map.parquet")[
                ["row_id", "d2v_id"]]
            pr = pr.merge(mp, on="d2v_id", how="left")
        pr = pr.rename(columns={"D": "D300K_P2"})[["row_id", "D300K_P2"]]
        df = df.drop(columns=["D300K_P2"]).merge(pr, on="row_id", how="left")
    df["D300K_EXT5"] = apply_ext5(df)
    ext_cols = ["D300K_P2" if c == "D" else c for c, *_ in EXT5]
    print(f"[ext5] coverage {df[ext_cols].notna().all(1).mean():.3f}", flush=True)

    # ---- folds shared by all methods
    from benchmark_calibrate_eval import make_folds
    strata, splitter = make_folds(df, n_splits=args.folds, seed=args.seed)
    fold = np.full(len(df), -1, dtype=int)
    X0 = df["expected"].to_numpy().reshape(-1, 1)
    for k, (_, te) in enumerate(splitter.split(X0, strata, groups=df["chart_group"])):
        fold[te] = k
    df["fold"] = fold

    methods = {}
    for key in ("D300K_P2", "D300K_EXT5", "RM_L", "F180_L", "D2V_A20D_P"):
        q = Path(args.pred_dir) / f"{key}.parquet"
        if key in df.columns:
            methods[key] = (df[key].to_numpy(float), False)
        elif q.exists():
            pr = pd.read_parquet(q)[["row_id", "d_m"]].rename(columns={"d_m": key})
            df = df.merge(pr, on="row_id", how="left")
            methods[key] = (df[key].to_numpy(float), False)
    for key, col in (("sunny_star", "sunny"), ("msd_overall", "msd")):
        methods[key] = (df[col].to_numpy(float), False)

    y = df["expected"].to_numpy(float)
    for name in PUBLISHED:
        fp = Path(args.benchmark) / "results" / f"{name}.csv"
        if not fp.exists():
            continue
        raw = pd.read_csv(fp, dtype=str, keep_default_na=False)
        raw["row_id"] = [f"b{i:04d}" for i in range(len(raw))]
        raw = raw[raw["row_id"].isin(df["row_id"])].copy()
        got = pd.to_numeric(raw["got"], errors="coerce")
        s = pd.Series(np.nan, index=df.index)
        pos = {r: i for i, r in enumerate(df["row_id"].tolist())}
        for rid, g in zip(raw["row_id"], got):
            if np.isfinite(g) and rid in pos:
                s.iloc[pos[rid]] = float(g)
        methods[name] = (s.to_numpy(float), True)  # native Dan

    rows = []
    oof_all = df[["row_id", "expected", "family", "chart_group", "fold"]].copy()
    for name, (x, native) in methods.items():
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 50:
            print(f"[skip] {name}: n={ok.sum()}")
            continue
        pred = np.full(len(df), np.nan)
        for k in range(args.folds):
            tr = ok & (df["fold"].to_numpy() != k)
            te = ok & (df["fold"].to_numpy() == k)
            if tr.sum() < 20 or te.sum() == 0:
                continue
            A = np.c_[np.ones(tr.sum()), x[tr]]
            coef, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
            pred[te] = coef[0] + coef[1] * x[te]
        m = _met(y[ok], pred[ok])
        b = boot(y[ok], pred[ok], df.loc[ok, "chart_group"].to_numpy(), x[ok],
                 args.bootstrap, args.seed)
        m_raw = _met(y[ok], x[ok])
        row = {"method": name, "coverage": float(ok.mean()), "native_dan": bool(native),
               **m, **b,
               "spearman_raw": m_raw["spearman"], "kendall_raw": m_raw["kendall"],
               "mae_raw": m_raw["mae"] if native else None}
        rows.append(row)
        oof_all[name] = pred
        print(f"[{name}] n={m['n']} MAE={m['mae']:.4f} rho={m['spearman']:.4f} "
              f"raw_rho={_met(y[ok], x[ok])['spearman']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    oof_all.to_parquet(out / "oof.parquet", index=False)
    lines = ["# VSRG Dan benchmark — fixed180 SOTA, 5-fold linear beta", "",
             "Calibration: expected ~ a + beta * score, OLS, fitted on 4 folds and "
             "applied out-of-fold (5 chart-group folds, seed 0).",
             "raw_* columns are uncalibrated (only ordering is meaningful for latent scores).",
             "", "| method | cov | MAE(cal) | RMSE | bias | R2 | rho(cal) | rho(raw) | MAE 95% CI |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        ci = f"[{r['mae_ci_lo']:.4f}, {r['mae_ci_hi']:.4f}]" if r["mae_ci_lo"] is not None else ""
        lines.append(f"| {r['method']} | {r['coverage']:.1%} | {r['mae']:.4f} | {r['rmse']:.4f} | "
                     f"{r['bias']:+.4f} | {r['r2']:.4f} | {r['spearman']:.4f} | "
                     f"{r['spearman_raw']:.4f} | {ci} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
