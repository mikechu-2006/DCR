#!/usr/bin/env python3
"""local_diag_alignment -- 口径对齐 + 局部/全局诊断（可复现 docs/local_difficulty_diagnostics.md §1–§4）.

本地只读输入（均为仓库内已有产物）:
  results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/core_test_e2.parquet   (394,004 cores / 1,362 charts)
  results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/x_e0_threshold_test.parquet
  results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/x_e2_threshold_test.parquet
  results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/sunny_curves_test.jsonl
  results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/d_sunny.json                 (对照)
  results/d2v_e1_e3/h4c/a20d/history_core/s1/history_core.json                   (val 冻结 beta)
  results/d2v_e1_e3/h4c/a20d/history_core/s1/paired_{mean,threshold}.json        (臂间 paired CI)
  results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/sunny_diag/window_inst_sunny.parquet (30 图 pilot 窗口表)
  data/processed/step1_h4c_s1.parquet

输出（--out-dir 下）:
  variance_decomposition.{json,csv}  §2 d/s/r 的 between/within chart 方差分解 + chart bootstrap CI
  sunny_correlations.{json,csv}      §3 core-level d/s(/r) 对 Sunny inst/prefix mean/prefix star
  pilot_alignment.{json,csv}         §1 30 图 pilot 窗口级阶梯 + 同 30 图的 core-level 对照
  score_comparison.{json,csv}        §4 global-only 分数对照（pair NLL, val-frozen beta）
  alignment_checks.json              复现/口径核对

用法:
  python scripts/local_diag_alignment.py            # 全部
  python scripts/local_diag_alignment.py --sections 2,4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import probe_threshold_pool as ptp  # noqa: E402

DEFAULTS = {
    "core": "results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/core_test_e2.parquet",
    "sunny": "results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/sunny_curves_test.jsonl",
    "d_sunny": "results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/d_sunny.json",
    "x_e0": "results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/x_e0_threshold_test.parquet",
    "x_e2": "results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/x_e2_threshold_test.parquet",
    "history_core": "results/d2v_e1_e3/h4c/a20d/history_core/s1/history_core.json",
    "paired_mean": "results/d2v_e1_e3/h4c/a20d/history_core/s1/paired_mean.json",
    "paired_threshold": "results/d2v_e1_e3/h4c/a20d/history_core/s1/paired_threshold.json",
    "pilot_windows": "results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/sunny_diag/window_inst_sunny.parquet",
    "pilot_manifest": "results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/sunny_diag/graph_manifest.jsonl",
    "split_table": "data/processed/step1_h4c_s1.parquet",
    "out_dir": "results/d2v_e1_e3/h4c/a20d/local_diag",
}
DELTA = 0.035
PAIRS = {
    "d_inst": ("d", "inst"), "s_inst": ("s", "inst"), "r_inst": ("r", "inst"),
    "d_pref_mean": ("d", "pref_mean"), "s_pref_mean": ("s", "pref_mean"),
    "r_pref_mean": ("r", "pref_mean"),
    "d_pref_star": ("d", "pref_star"), "s_pref_star": ("s", "pref_star"),
    "r_pref_star": ("r", "pref_star"),
}


# --------------------------------------------------------------------- utils
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def corr(x, y, kind="spearman") -> float:
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float((spearmanr if kind == "spearman" else pearsonr)(x[ok], y[ok])[0])


def detrend(t, *ys):
    A = np.c_[np.asarray(t, float), np.ones(len(t))]
    out = []
    for y in ys:
        y = np.asarray(y, float)
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        out.append(y - A @ beta)
    return out


def summarise(vals) -> dict:
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "median": None, "mean": None, "pos_frac": None}
    return {"n": int(v.size), "median": float(np.median(v)),
            "mean": float(v.mean()), "pos_frac": float((v > 0).mean())}


# ------------------------------------------------------------------ §2 variance
def chart_stats(x, w, ptr):
    """Per-chart sufficient statistics for a (possibly weighted) variance split."""
    n = np.add.reduceat(w, ptr[:-1])
    s1 = np.add.reduceat(w * x, ptr[:-1])
    s2 = np.add.reduceat(w * x * x, ptr[:-1])
    return n, s1, s2


def var_components(stats, mult):
    """Between/within/total variance for one resample weighting 'mult' over charts."""
    n, s1, s2 = stats
    N = float(mult @ n)
    grand = float(mult @ s1) / N
    between = float(mult @ (s1 * s1 / np.maximum(n, 1e-12)) - 2.0 * grand * float(mult @ s1)
                    + grand * grand * N) / N
    within = float(mult @ (s2 - s1 * s1 / np.maximum(n, 1e-12))) / N
    total = float(mult @ s2) / N - grand * grand
    return between, within, total, grand


def variance_decomposition(core, n_boot=2000, seed=0) -> dict:
    bid = core.beatmap_id.to_numpy(np.int64)
    order = np.argsort(bid, kind="stable")
    bs = bid[order]
    change = np.flatnonzero(np.r_[True, bs[1:] != bs[:-1]])
    ptr = np.r_[change, len(bs)]
    n_charts = len(ptr) - 1
    rng = np.random.default_rng(seed)
    mult_boot = rng.multinomial(n_charts, np.full(n_charts, 1.0 / n_charts),
                                size=n_boot).astype(np.float64)
    ones = np.ones(len(core), dtype=np.float64)
    nmass = core.n.to_numpy(np.float64)[order]
    out = {"n_cores": int(len(core)), "n_charts": int(n_charts),
           "n_boot": int(n_boot), "seed": int(seed), "rows": []}
    for var in ("d", "s", "r"):
        x = core[var].to_numpy(np.float64)[order]
        for tag, w in (("unweighted", ones), ("judgement_weighted", nmass)):
            st = chart_stats(x, w, ptr)
            mult0 = np.ones(n_charts, dtype=np.float64)
            between, within, total, _ = var_components(st, mult0)
            bs_between, bs_within, bs_total = [], [], []
            for m in mult_boot:
                b_, w_, t_, _ = var_components(st, m)
                bs_between.append(b_); bs_within.append(w_); bs_total.append(t_)
            bs_between = np.asarray(bs_between); bs_within = np.asarray(bs_within)
            bs_total = np.asarray(bs_total)
            share = bs_between / np.maximum(bs_total, 1e-12)
            row = {
                "variable": var, "weighting": tag,
                "between_var": between, "within_var": within, "total_var": total,
                "between_share": between / total if total > 0 else None,
                "within_share": within / total if total > 0 else None,
                "between_sd": float(np.sqrt(max(between, 0.0))),
                "within_sd": float(np.sqrt(max(within, 0.0))),
                "total_sd": float(np.sqrt(max(total, 0.0))),
                "between_share_ci95": [float(np.quantile(share, 0.025)),
                                       float(np.quantile(share, 0.975))],
                "between_ci95": [float(np.quantile(bs_between, 0.025)),
                                 float(np.quantile(bs_between, 0.975))],
                "within_ci95": [float(np.quantile(bs_within, 0.025)),
                                float(np.quantile(bs_within, 0.975))],
            }
            out["rows"].append(row)
    d = core.d.to_numpy(np.float64); s = core.s.to_numpy(np.float64)
    r = core.r.to_numpy(np.float64)
    w = core.n.to_numpy(np.float64)
    def wm(a):
        return float(np.average(a, weights=w))
    vd = float(np.average((d - wm(d)) ** 2, weights=w))
    vs = float(np.average((s - wm(s)) ** 2, weights=w))
    vr = float(np.average((r - wm(r)) ** 2, weights=w))
    cov = (vr - vd - vs) / 2.0
    out["r_variance_accounting_judgement_weighted"] = {
        "var_d": vd, "var_s": vs, "var_r": vr, "cov_ds": cov,
        "frac_var_d_of_r": vd / vr if vr > 0 else None,
        "frac_var_s_of_r": vs / vr if vr > 0 else None,
        "frac_cov_of_r": 2.0 * cov / vr if vr > 0 else None,
    }
    return out


# --------------------------------------------------------------- §3 sunny corr
def load_sunny(path: str) -> dict:
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("error") or "star" not in r:
                continue
            d[int(r["chart_id"])] = r
    return d


def sunny_frame(core: pd.DataFrame, sunny: dict) -> pd.DataFrame:
    frames = []
    for cid, g in core.groupby("beatmap_id", sort=False):
        s = sunny.get(int(cid))
        if s is None:
            continue
        t = g.t_ms.to_numpy(float) + 300.0
        times = np.asarray(s["times"], float)
        vals = np.asarray(s["values"], float)
        inst = np.interp(t, times, vals)
        pt = np.asarray(s["prefix_t"], float)
        ps = np.asarray([np.nan if v is None else float(v) for v in s["prefix_star"]], float)
        ok = np.isfinite(ps)
        pref_star = np.interp(t, pt[ok], ps[ok]) if ok.sum() >= 2 else np.full(len(t), np.nan)
        tt = np.r_[0.0, times]
        vv = np.r_[vals[0], vals]
        cint = np.r_[0.0, np.cumsum(0.5 * (vv[1:] + vv[:-1]) * np.diff(tt))]
        pref_mean = np.interp(t, tt, cint) / np.maximum(t, 1.0)
        frames.append(pd.DataFrame({
            "beatmap_id": int(cid), "t_ms": g.t_ms.to_numpy(float),
            "d": g.d.to_numpy(float), "s": g.s.to_numpy(float), "r": g.r.to_numpy(float),
            "inst": inst, "pref_star": pref_star, "pref_mean": pref_mean,
            "star": float(s["star"]),
        }))
    return pd.concat(frames, ignore_index=True)


def sunny_corr_table(df: pd.DataFrame, min_cores: int = 8) -> dict:
    out = {"n_cores": int(len(df)), "n_charts": int(df.beatmap_id.nunique())}
    out["pooled"] = {k: {"pearson": corr(df[x], df[y], "pearson"),
                         "spearman": corr(df[x], df[y], "spearman")}
                     for k, (x, y) in PAIRS.items()}
    within, within_dt = {}, {}
    for _, g in df.groupby("beatmap_id"):
        if len(g) < min_cores:
            continue
        for k, (x, y) in PAIRS.items():
            within.setdefault(k, []).append(corr(g[x], g[y]))
            xv = g[x].to_numpy(float); yv = g[y].to_numpy(float)
            ok = np.isfinite(xv) & np.isfinite(yv)
            if ok.sum() < min_cores:
                within_dt.setdefault(k, []).append(float("nan"))
                continue
            rx, ry = detrend(g.t_ms.to_numpy(float)[ok], xv[ok], yv[ok])
            within_dt.setdefault(k, []).append(corr(rx, ry))
    out["within_chart"] = {k: summarise(v) for k, v in within.items()}
    out["within_chart_detrended"] = {k: summarise(v) for k, v in within_dt.items()}
    ch = df.groupby("beatmap_id").agg(d_mean=("d", "mean"), s_mean=("s", "mean"),
                                      r_mean=("r", "mean"), star=("star", "first"),
                                      n_cores=("d", "size")).reset_index()
    out["chart_level"] = {
        "n": int(len(ch)),
        "d_mean_star_spearman": corr(ch.d_mean, ch.star),
        "s_mean_star_spearman": corr(ch.s_mean, ch.star),
        "r_mean_star_spearman": corr(ch.r_mean, ch.star),
        "d_mean_vs_s_mean_spearman": corr(ch.d_mean, ch.s_mean),
        "d_mean_vs_s_mean_pearson": corr(ch.d_mean, ch.s_mean, "pearson"),
    }
    return out


# ---------------------------------------------------------------- §1 pilot
def pilot_alignment(args) -> dict:
    man = Path(ROOT / args.pilot_manifest)
    chart_ids = []
    for line in man.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        try:
            chart_ids.append(int(r.get("row_id", r.get("chart_id"))))
        except Exception:
            continue
    charts30 = sorted(set(chart_ids))
    out = {"pilot_charts": charts30, "n_pilot_charts": len(charts30)}

    core = pd.read_parquet(ROOT / args.core)
    sunny = load_sunny(str(ROOT / args.sunny))
    sub = core[core.beatmap_id.isin(set(charts30))]
    df30 = sunny_frame(sub, sunny)
    out["core_level_30charts"] = sunny_corr_table(df30)

    dw = pd.read_parquet(ROOT / args.pilot_windows)
    pairs = {
        "notemean_local": ("notemean", "local"),
        "notemean_pref_mean": ("notemean", "pref_mean"),
        "notemean_pref_max": ("notemean", "pref_max"),
        "notemean_x": ("notemean", "x"),
        "x_local": ("x", "local"),
        "x_pref_mean": ("x", "pref_mean"),
        "mean_d_local": ("mean_d", "local"),
    }
    rows = []
    for name, (a, b) in pairs.items():
        rec = {"pair": name, "pooled_spearman": corr(dw[a], dw[b])}
        ac = dw[a] - dw.groupby("chart")[a].transform("mean")
        bc = dw[b] - dw.groupby("chart")[b].transform("mean")
        rec["chart_centered_pooled_spearman"] = corr(ac, bc)
        rec["label_centered_only_spearman"] = corr(dw[a], bc)
        within, within_dt = [], []
        for _, g in dw.groupby("chart"):
            if len(g) < 5:
                continue
            within.append(corr(g[a], g[b]))
            t = g.win.to_numpy(float) * 16.0
            ra, rb = detrend(t, g[a].to_numpy(float), g[b].to_numpy(float))
            within_dt.append(corr(ra, rb))
        rec["within_chart"] = summarise(within)
        rec["within_chart_detrended"] = summarise(within_dt)
        rows.append(rec)
    out["window_level_pilot"] = {"n_windows": int(len(dw)),
                                 "n_charts": int(dw.chart.nunique()), "rows": rows}
    by = {r["pair"]: r for r in rows}
    expected = {
        "pooled notemean vs local": ("notemean_local", "pooled_spearman", -0.016),
        "pooled notemean vs prefix mean": ("notemean_pref_mean", "pooled_spearman", 0.074),
        "pooled notemean vs prefix max": ("notemean_pref_max", "pooled_spearman", 0.193),
        "pooled notemean vs window x": ("notemean_x", "pooled_spearman", 0.818),
        "pooled x vs local": ("x_local", "pooled_spearman", 0.229),
        "centered notemean vs local": ("notemean_local", "chart_centered_pooled_spearman", -0.149),
        "centered-label x vs local": ("x_local", "label_centered_only_spearman", 0.105),
    }
    checks = {}
    for label, (pair, key, val) in expected.items():
        got = by[pair][key]
        checks[label] = {"doc_value": val, "recomputed": got,
                         "abs_diff": abs(got - val) if got is not None else None}
    out["doc_section8_reproduction"] = checks
    return out


# --------------------------------------------------------------- §4 scores
def build_pairs_with_players(test: pd.DataFrame, pos: dict):
    ii, jj, yy, pp = [], [], [], []
    n_players = 0
    for p, (_, g) in enumerate(test.groupby("player_id", sort=False)):
        idx = g.beatmap_id.map(pos).to_numpy(np.int64)
        lo = g["loss"].to_numpy(np.float64)
        tri = np.triu_indices(idx.size, 1)
        ii.append(idx[tri[0]]); jj.append(idx[tri[1]])
        a, b = lo[tri[0]], lo[tri[1]]
        yy.append(np.where(a < b, 1.0, np.where(a == b, 0.5, 0.0)))
        pp.append(np.full(tri[0].size, p, np.int32))
        n_players = p + 1
    return (np.concatenate(ii).astype(np.int32), np.concatenate(jj).astype(np.int32),
            np.concatenate(yy).astype(np.float64), np.concatenate(pp).astype(np.int32),
            n_players)


def nll_terms(score, beta, ia, ib, y):
    z = beta * (score[ib].astype(np.float64) - score[ia].astype(np.float64))
    return np.logaddexp(0.0, z) - y * z


def pair_nll(score, beta, ia, ib, y) -> float:
    return float(nll_terms(score, beta, ia, ib, y).mean())


def fit_beta_rank(score, ia, ib, y, lo=1e-9, hi=1e3) -> float:
    """rank-v1 protocol: MLE beta>=0 by derivative bisection (raw score coords)."""
    from scipy.optimize import brentq
    from scipy.special import expit
    dz = (score[ib].astype(np.float64) - score[ia].astype(np.float64))
    def deriv(beta):
        return float(np.dot(expit(beta * dz) - y, dz))
    if deriv(0.0) >= 0.0:
        return 0.0
    while hi < 1e3 and deriv(hi) <= 0.0:
        hi *= 2.0
    if deriv(hi) <= 0.0:
        return 1e3
    return float(brentq(deriv, lo, hi, xtol=1e-10, rtol=1e-12, maxiter=300))


def player_bootstrap_delta(scoreA, betaA, scoreB, betaB, ia, ib, y, player, n_players,
                           n_boot=2000, seed=0, chunk=250):
    la = nll_terms(scoreA, betaA, ia, ib, y)
    lb = nll_terms(scoreB, betaB, ia, ib, y)
    LA = np.bincount(player, weights=la, minlength=n_players)
    LB = np.bincount(player, weights=lb, minlength=n_players)
    M = np.bincount(player, minlength=n_players).astype(np.float64)
    point = float(LA.sum() / M.sum() - LB.sum() / M.sum())
    rng = np.random.default_rng(seed)
    pvec = np.full(n_players, 1.0 / n_players)
    deltas = []
    left = n_boot
    while left > 0:
        b = min(chunk, left); left -= b
        mult = rng.multinomial(n_players, pvec, size=b).astype(np.float64)
        den = mult @ M
        deltas.append((mult @ LA) / den - (mult @ LB) / den)
    d = np.concatenate(deltas)
    return {"delta_nll": point,
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "se": float(d.std(ddof=1)), "n_boot": int(n_boot)}


def score_comparison(args) -> dict:
    core = pd.read_parquet(ROOT / args.core)
    df = pd.read_parquet(ROOT / args.split_table,
                         columns=["player_id", "beatmap_id", "loss", "split"])
    test = df[df.split == "test"].copy()
    ids = np.unique(core.beatmap_id.to_numpy())
    pos = {int(c): i for i, c in enumerate(ids)}
    test = test[test.beatmap_id.isin(set(pos))]
    ia, ib, y, player, n_players = build_pairs_with_players(test, pos)

    hc = json.loads((ROOT / args.history_core).read_text(encoding="utf-8"))
    pm = json.loads((ROOT / args.paired_mean).read_text(encoding="utf-8"))
    pt = json.loads((ROOT / args.paired_threshold).read_text(encoding="utf-8"))
    b0m = hc["arms"]["e0"]["mean"]["beta"]; b0t = hc["arms"]["e0"]["threshold"]["beta"]
    b2m = hc["arms"]["e2"]["mean"]["beta"]; b2t = hc["arms"]["e2"]["threshold"]["beta"]

    bid = core.beatmap_id.to_numpy(np.int64)
    order = np.argsort(bid, kind="stable"); bs = bid[order]
    change = np.flatnonzero(np.r_[True, bs[1:] != bs[:-1]])
    ptr = np.r_[change, len(bs)]
    n = core.n.to_numpy(np.float64)[order]
    d = core.d.to_numpy(np.float64)[order]
    s = core.s.to_numpy(np.float64)[order]
    W = np.add.reduceat(n, ptr[:-1])
    mean_d_c = np.add.reduceat(n * d, ptr[:-1]) / W
    mean_s_c = np.add.reduceat(n * s, ptr[:-1]) / W
    mean_r_c = mean_d_c + mean_s_c
    thr_d_c, _ = ptp.chart_scores(d, n, ptr, DELTA)
    thr_r_c, _ = ptp.chart_scores(d + s, n, ptr, DELTA)
    chart_ids = bs[change]
    mi = np.searchsorted(ids, chart_ids)

    def to_ids(vals):
        v = np.zeros(len(ids)); v[mi] = vals; return v

    mean_d = to_ids(mean_d_c); mean_s = to_ids(mean_s_c); mean_r = to_ids(mean_r_c)
    thr_d = to_ids(thr_d_c); thr_r = to_ids(thr_r_c)
    x_e0 = np.zeros(len(ids)); x_e0[:] = np.nan
    x_e2 = np.zeros(len(ids)); x_e2[:] = np.nan
    for path, arr in ((args.x_e0, x_e0), (args.x_e2, x_e2)):
        tab = pd.read_parquet(ROOT / path).set_index("beatmap_id").reindex(ids)
        arr[:] = tab.x.to_numpy()
    if not np.isfinite(x_e0).all():
        raise SystemExit("x_e0 has missing charts")

    scores = {"mean_d": mean_d, "mean_r": mean_r, "thr_d": thr_d, "thr_r": thr_r}
    refit = {}
    beta_agree = {}
    for k, v in scores.items():
        b, nll = ptp.fit_beta(v, ia, ib, y)
        b_rank = fit_beta_rank(v, ia, ib, y)
        refit[k] = {"beta_test_optimal": float(b), "nll_at_beta_test_optimal": float(nll),
                    "beta_rank_bisection": float(b_rank),
                    "nll_at_beta_rank_bisection": pair_nll(v, b_rank, ia, ib, y)}
        beta_agree[k] = {"beta_ptp_bounded": float(b), "beta_rank_bisection": float(b_rank),
                         "abs_diff": abs(float(b) - b_rank),
                         "nll_abs_diff": abs(float(nll) - refit[k]["nll_at_beta_rank_bisection"])}

    protocol = []
    repro = {}
    for name, tab in (
        ("e0_mean", {"beta": b0m, "nll": hc["arms"]["e0"]["mean"]["test_nll"]}),
        ("e0_threshold", {"beta": b0t, "nll": hc["arms"]["e0"]["threshold"]["test_nll"]}),
        ("e2_mean", {"beta": b2m, "nll": hc["arms"]["e2"]["mean"]["test_nll"]}),
        ("e2_threshold", {"beta": b2t, "nll": hc["arms"]["e2"]["threshold"]["test_nll"]}),
    ):
        rec = {"score": name, "beta_val_frozen": tab["beta"],
               "test_pair_nll_repo": tab["nll"]}
        rec["test_pair_nll_recomputed"] = None
        if name == "e0_threshold":
            rec["test_pair_nll_recomputed"] = pair_nll(x_e0, b0t, ia, ib, y)
        elif name == "e2_threshold":
            rec["test_pair_nll_recomputed"] = pair_nll(x_e2, b2t, ia, ib, y)
        elif name == "e2_mean":
            rec["test_pair_nll_recomputed"] = pair_nll(mean_r, b2m, ia, ib, y)
        else:
            rec["note"] = ("仓库内无本地 mean-d 分数表（需要 core val/test cache）；"
                           "该值直接取自 history_core.json 的 val-beta 冻结结果")
        if rec["test_pair_nll_recomputed"] is not None:
            repro[name] = abs(rec["test_pair_nll_recomputed"] - tab["nll"])
        protocol.append(rec)
    out = {"protocol_table": protocol, "reproduction_abs_diff": repro}

    same_head = {}
    for k, v in scores.items():
        same_head[k] = {
            "beta_test_optimal": refit[k]["beta_test_optimal"],
            "nll_test_optimal": refit[k]["nll_at_beta_test_optimal"],
            "nll_at_beta_e2_mean": pair_nll(v, b2m, ia, ib, y),
            "nll_at_beta_e2_threshold": pair_nll(v, b2t, ia, ib, y),
        }
    out["same_head_e2"] = same_head
    out["beta_optimizer_agreement"] = beta_agree
    out["frozen_betas"] = {"beta_e2_mean": b2m, "beta_e2_threshold": b2t,
                           "beta_e0_mean": b0m, "beta_e0_threshold": b0t}

    deltas = {}
    def add_delta(name, A, bA, B, bB):
        r = player_bootstrap_delta(A, bA, B, bB, ia, ib, y, player, n_players)
        r.update({"A": name.split("|")[0], "B": name.split("|")[1],
                  "beta_A": bA, "beta_B": bB})
        deltas[name] = r
    add_delta("mean_r|mean_d", mean_r, b2m, mean_d, b2m)
    add_delta("thr_r|thr_d", thr_r, b2t, thr_d, b2t)
    add_delta("thr_r|mean_r", thr_r, b2t, mean_r, b2m)
    add_delta("mean_r|mean_d_testopt", mean_r, b2m, mean_d, refit["mean_d"]["beta_test_optimal"])
    add_delta("thr_r|thr_d_testopt", thr_r, b2t, thr_d, refit["thr_d"]["beta_test_optimal"])
    add_delta("thr_d|mean_d_testopt", thr_d, refit["thr_d"]["beta_test_optimal"],
              mean_d, refit["mean_d"]["beta_test_optimal"])
    add_delta("thr_r|mean_d", thr_r, b2t, mean_d, refit["mean_d"]["beta_test_optimal"])
    out["paired_deltas"] = deltas

    out["repo_paired_ci"] = {
        "e2_mean_vs_e0_mean": pm["arms"]["e2"],
        "e2_threshold_vs_e0_threshold": pt["arms"]["e2"],
        "e2_shuffle_threshold_vs_e0_threshold": pt["arms"]["e2_shuffle"],
    }

    delta_scan = []
    for delta in (0.01, 0.02, 0.035, 0.05, 0.1):
        xd, _ = ptp.chart_scores(d, n, ptr, delta)
        xr, _ = ptp.chart_scores(d + s, n, ptr, delta)
        Xd = to_ids(xd); Xr = to_ids(xr)
        bd, nd = ptp.fit_beta(Xd, ia, ib, y)
        br, nr = ptp.fit_beta(Xr, ia, ib, y)
        delta_scan.append({"delta": delta,
                           "thr_d_test_optimal_nll": float(nd), "thr_d_beta": float(bd),
                           "thr_r_test_optimal_nll": float(nr), "thr_r_beta": float(br)})
    out["delta_sensitivity"] = delta_scan

    out["score_correlations"] = {
        "mean_d_vs_mean_s": {"pearson": corr(mean_d, mean_s, "pearson"),
                             "spearman": corr(mean_d, mean_s)},
        "thr_d_vs_mean_d": {"pearson": corr(thr_d, mean_d, "pearson"),
                            "spearman": corr(thr_d, mean_d)},
        "thr_r_vs_mean_r": {"pearson": corr(thr_r, mean_r, "pearson"),
                            "spearman": corr(thr_r, mean_r)},
        "x_e0_vs_x_e2": {"pearson": corr(x_e0, x_e2, "pearson"),
                         "spearman": corr(x_e0, x_e2)},
        "x_e2_vs_thr_r_recomputed_max_abs_diff": float(np.nanmax(np.abs(x_e2 - thr_r))),
    }
    out["coverage"] = {
        "n_test_charts": int(len(ids)),
        "n_test_rows": int(len(test)),
        "n_test_pairs": int(len(y)),
        "n_test_player_segments": int(n_players),
        "n_mean_d_missing": int(np.sum(~np.isfinite(mean_d))),
        "n_x_e0_missing": int(np.sum(~np.isfinite(x_e0))),
        "n_x_e2_missing": int(np.sum(~np.isfinite(x_e2))),
    }
    return out


# --------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v)
    ap.add_argument("--sections", default="1,2,3,4")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    out_dir = Path(ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = {s.strip() for s in args.sections.split(",") if s.strip()}
    manifest = {"args": vars(args), "sections": sorted(sections),
                "delta": DELTA, "python": sys.version.split()[0]}
    checks = {}

    if "2" in sections:
        print("[diag] §2 variance decomposition ...", flush=True)
        core = pd.read_parquet(ROOT / args.core)
        var = variance_decomposition(core, n_boot=args.n_boot, seed=args.seed)
        write_json(out_dir / "variance_decomposition.json", var)
        pd.DataFrame(var["rows"]).to_csv(out_dir / "variance_decomposition.csv", index=False)
        checks["variance_shares_sum_to_one"] = {
            str((r["variable"], r["weighting"])): (r["between_share"] or 0) + (r["within_share"] or 0)
            for r in var["rows"]}
        print("[diag]   d between-share (unweighted) = %.3f"
              % var["rows"][0]["between_share"], flush=True)

    if "3" in sections:
        print("[diag] §3 sunny correlations ...", flush=True)
        core = pd.read_parquet(ROOT / args.core)
        sunny = load_sunny(str(ROOT / args.sunny))
        df = sunny_frame(core, sunny)
        tab = sunny_corr_table(df)
        write_json(out_dir / "sunny_correlations.json", tab)
        rows = []
        for pair in PAIRS:
            rows.append({"pair": pair,
                         "pooled_pearson": tab["pooled"][pair]["pearson"],
                         "pooled_spearman": tab["pooled"][pair]["spearman"],
                         "within_n": tab["within_chart"][pair]["n"],
                         "within_median": tab["within_chart"][pair]["median"],
                         "within_mean": tab["within_chart"][pair]["mean"],
                         "within_pos_frac": tab["within_chart"][pair]["pos_frac"],
                         "detrended_n": tab["within_chart_detrended"][pair]["n"],
                         "detrended_median": tab["within_chart_detrended"][pair]["median"],
                         "detrended_mean": tab["within_chart_detrended"][pair]["mean"],
                         "detrended_pos_frac": tab["within_chart_detrended"][pair]["pos_frac"]})
        pd.DataFrame(rows).to_csv(out_dir / "sunny_correlations.csv", index=False)
        old = json.loads((ROOT / args.d_sunny).read_text(encoding="utf-8"))
        diffs = {}
        for lvl in ("pooled", "within_chart", "within_chart_detrended"):
            for pair in PAIRS:
                if pair in old.get(lvl, {}):
                    for k, v in old[lvl][pair].items():
                        if isinstance(v, (int, float)):
                            new_v = tab[lvl][pair].get(k)
                            if isinstance(new_v, (int, float)):
                                diffs[str((lvl, pair, k))] = abs(v - new_v)
        checks["d_sunny_json_max_abs_diff"] = {
            "max_abs_diff": float(max(diffs.values())) if diffs else None,
            "n_stats": len(diffs)}
        checks["d_sunny_json_charts"] = {"old": old.get("n_charts"),
                                         "new": tab["n_charts"]}
        checks["core_level_1200_d_inst_pooled_spearman"] = tab["pooled"]["d_inst"]["spearman"]
        print("[diag]   d_sunny max abs diff = %.3g"
              % (max(diffs.values()) if diffs else 0.0), flush=True)

    if "1" in sections:
        print("[diag] §1 pilot alignment ...", flush=True)
        pilot = pilot_alignment(args)
        write_json(out_dir / "pilot_alignment.json", pilot)
        rows = []
        for r in pilot["window_level_pilot"]["rows"]:
            rows.append({"pair": r["pair"],
                         "pooled_spearman": r["pooled_spearman"],
                         "chart_centered_pooled_spearman": r["chart_centered_pooled_spearman"],
                         "label_centered_only_spearman": r["label_centered_only_spearman"],
                         "within_n": r["within_chart"]["n"],
                         "within_median": r["within_chart"]["median"],
                         "within_mean": r["within_chart"]["mean"],
                         "within_pos_frac": r["within_chart"]["pos_frac"],
                         "detrended_n": r["within_chart_detrended"]["n"],
                         "detrended_median": r["within_chart_detrended"]["median"],
                         "detrended_mean": r["within_chart_detrended"]["mean"],
                         "detrended_pos_frac": r["within_chart_detrended"]["pos_frac"]})
        pd.DataFrame(rows).to_csv(out_dir / "pilot_alignment.csv", index=False)
        checks["pilot_section8_reproduction"] = pilot["doc_section8_reproduction"]
        checks["pilot_30charts_core_level_d_inst_pooled_spearman"] = {
            "token_pilot_doc_value": 0.133,
            "core_level_same_30_charts": pilot["core_level_30charts"]["pooled"]["d_inst"]["spearman"],
            "core_level_all_1200_charts": None,
        }

    if "4" in sections:
        print("[diag] §4 score-level global-only comparison ...", flush=True)
        sc = score_comparison(args)
        write_json(out_dir / "score_comparison.json", sc)
        rows = []
        for r in sc["protocol_table"]:
            rows.append({"table": "protocol", "score": r["score"],
                         "beta_val_frozen": r["beta_val_frozen"],
                         "test_pair_nll": r["test_pair_nll_repo"],
                         "test_pair_nll_recomputed": r["test_pair_nll_recomputed"]})
        for k, v in sc["same_head_e2"].items():
            rows.append({"table": "same_head_e2", "score": k,
                         "beta_test_optimal": v["beta_test_optimal"],
                         "test_pair_nll": v["nll_test_optimal"],
                         "nll_at_beta_e2_mean": v["nll_at_beta_e2_mean"],
                         "nll_at_beta_e2_threshold": v["nll_at_beta_e2_threshold"]})
        pd.DataFrame(rows).to_csv(out_dir / "score_comparison.csv", index=False)
        checks["history_core_nll_reproduction_abs_diff"] = sc["reproduction_abs_diff"]
        checks["beta_optimizer_agreement"] = sc["beta_optimizer_agreement"]
        print("[diag]   protocol NLLs: " + ", ".join(
            "%s=%.6f" % (r["score"], r["test_pair_nll_repo"]) for r in sc["protocol_table"]),
            flush=True)
        for name, dlt in sc["paired_deltas"].items():
            print("  delta %-32s %+.6f  CI [%+.6f, %+.6f]"
                  % (name, dlt["delta_nll"], dlt["ci95"][0], dlt["ci95"][1]), flush=True)

    if ("core_level_1200_d_inst_pooled_spearman" in checks
            and "pilot_30charts_core_level_d_inst_pooled_spearman" in checks):
        checks["pilot_30charts_core_level_d_inst_pooled_spearman"]["core_level_all_1200_charts"] = \
            checks["core_level_1200_d_inst_pooled_spearman"]
    manifest["elapsed_sec"] = round(time.time() - t0, 1)
    write_json(out_dir / "alignment_checks.json", checks)
    write_json(out_dir / "manifest.json", manifest)
    print("[diag] done in %.1fs -> %s" % (time.time() - t0, out_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
