#!/usr/bin/env python3
"""analyze_d_sunny -- correlate per-core d/s/r with Sunny curves.

Inputs
------
--cores    per-core table (beatmap_id, t_ms, n, d, s, r) from export_core_scores.py
--sunny    JSONL from export_sunny_curves.mjs (star, public graph, prefix stars)
--x-e2     optional chart-score parquet (beatmap_id, x) for the E2 arm
--x-e0     optional chart-score parquet for E0
--out      JSON summary

Definitions
-----------
inst       public Sunny graph at the core midpoint (smoothed, 4 sigma ~ 3.2 s)
pref_star  Sunny star recomputed on the chart prefix [0, t) (length-scaled)
pref_mean  time-weighted mean of the public graph over [0, t) (cumulative load)

Reports pooled and within-chart correlations, the within-chart correlation after
removing the linear time trend, and chart-level Spearman against the full star.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", required=True)
    ap.add_argument("--sunny", required=True)
    ap.add_argument("--x-e2", default="")
    ap.add_argument("--x-e0", default="")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def load_sunny(path):
    d = {}
    for line in open(path, encoding="utf-8"):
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


def corr(x, y, kind="spearman"):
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


def main(argv=None) -> int:
    a = parse_args(argv)
    cores = pd.read_parquet(a.cores)
    sunny = load_sunny(a.sunny)
    print("[corr] cores=%d charts=%d sunny=%d" %
          (len(cores), cores.beatmap_id.nunique(), len(sunny)), flush=True)
    frames = []
    for cid, g in cores.groupby("beatmap_id", sort=False):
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
    df = pd.concat(frames, ignore_index=True)
    out = {"n_cores": int(len(df)), "n_charts": int(df.beatmap_id.nunique()),
           "n_sunny_used": int(df.beatmap_id.nunique())}

    pairs = {
        "d_inst": ("d", "inst"), "r_inst": ("r", "inst"),
        "d_pref_star": ("d", "pref_star"), "r_pref_star": ("r", "pref_star"),
        "d_pref_mean": ("d", "pref_mean"), "r_pref_mean": ("r", "pref_mean"),
        "s_pref_star": ("s", "pref_star"), "s_pref_mean": ("s", "pref_mean"),
        "s_inst": ("s", "inst"), "d_r": ("d", "r"),
    }
    out["pooled"] = {k: {"pearson": corr(df[x], df[y], "pearson"),
                         "spearman": corr(df[x], df[y], "spearman")}
                     for k, (x, y) in pairs.items()}

    within, within_dt = {}, {}
    for cid, g in df.groupby("beatmap_id"):
        if len(g) < 8:
            continue
        for k, (x, y) in pairs.items():
            within.setdefault(k, []).append(corr(g[x], g[y]))
            xv = g[x].to_numpy(float); yv = g[y].to_numpy(float)
            tv = g.t_ms.to_numpy(float)
            ok = np.isfinite(xv) & np.isfinite(yv)
            if ok.sum() < 8:
                within_dt.setdefault(k, []).append(float("nan"))
                continue
            rx, ry = detrend(tv[ok], xv[ok], yv[ok])
            within_dt.setdefault(k, []).append(corr(rx, ry))
    out["within_chart"] = {}
    out["within_chart_detrended"] = {}
    for name, src in (("within_chart", within), ("within_chart_detrended", within_dt)):
        for k, v in src.items():
            v = np.asarray(v, float)
            v = v[np.isfinite(v)]
            out[name][k] = {"n": int(v.size),
                            "median": float(np.median(v)) if v.size else float("nan"),
                            "mean": float(v.mean()) if v.size else float("nan"),
                            "pos_frac": float((v > 0).mean()) if v.size else float("nan")}

    ch = df.groupby("beatmap_id").agg(d_mean=("d", "mean"), r_mean=("r", "mean"),
                                      s_mean=("s", "mean"), star=("star", "first"),
                                      n=("d", "size")).reset_index()
    if a.x_e2:
        ch = ch.merge(pd.read_parquet(a.x_e2).rename(columns={"x": "x_e2"}),
                      on="beatmap_id", how="left")
    if a.x_e0:
        ch = ch.merge(pd.read_parquet(a.x_e0).rename(columns={"x": "x_e0"}),
                      on="beatmap_id", how="left")
    out["chart_level"] = {"n": int(len(ch)),
                          "d_mean_star": corr(ch.d_mean, ch.star),
                          "r_mean_star": corr(ch.r_mean, ch.star)}
    for c in ("x_e2", "x_e0"):
        if c in ch:
            out["chart_level"][f"{c}_star"] = corr(ch[c], ch.star)
    if "x_e2" in ch and "x_e0" in ch:
        ch["dx"] = ch.x_e2 - ch.x_e0
        out["chart_level"]["dx_star"] = corr(ch.dx, ch.star)
        out["chart_level"]["dx_d_mean"] = corr(ch.dx, ch.d_mean)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())