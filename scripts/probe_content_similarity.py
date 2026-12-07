#!/usr/bin/env python3
"""probe_content_similarity -- E1/E2/E3 for local core states.

E1 content validity: does cos(h_i,h_j) agree with hand-designed local descriptors?
E2 difficulty validity: does cos(h_i,h_j) predict |Delta Sunny| / |Delta MinaCalc|
   after controlling content, density, position and chart length?
E3 confounds: within/cross chart, length/density/position strata, PCA-whitened cosine.

Inputs are the a20d core cache (index.parquet + h.bin), a Sunny curve JSONL, the
split table, optional core scores, and optional .osu files for descriptors /
MinaCalc-approx.  Everything is CPU and sampled.

Example:
  .venv/bin/python scripts/probe_content_similarity.py \
    --core-cache data/processed/h4c_a20d_core_states --split test \
    --sunny results/.../sunny_curves_test.jsonl \
    --core-scores results/.../core_test_e2.parquet \
    --window-notes data/processed/h4c_a20d_window_notes.parquet \
    --osu-dir data/osu_cache --max-charts 200 --cores-per-chart 12 \
    --out-dir results/.../content_similarity
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DIM = 512
CORE_SEC = 0.6


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core-cache", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sunny", required=True)
    ap.add_argument("--core-scores", default="")
    ap.add_argument("--window-notes", default="")
    ap.add_argument("--split-table", default="")
    ap.add_argument("--osu-dir", default="")
    ap.add_argument("--minacalc", action="store_true", help="parse .osu and add MinaCalc-approx")
    ap.add_argument("--max-charts", type=int, default=200)
    ap.add_argument("--cores-per-chart", type=int, default=12)
    ap.add_argument("--max-within-pairs-per-chart", type=int, default=50)
    ap.add_argument("--n-cross-pairs", type=int, default=50000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def load_index(cache: Path, split: str) -> pd.DataFrame:
    p = cache / split / "index.parquet"
    idx = pd.read_parquet(p).reset_index(drop=True)
    idx["row"] = np.arange(len(idx), dtype=np.int64)
    return idx


def load_h(cache: Path, split: str, rows: np.ndarray) -> np.ndarray:
    p = cache / split / "h.bin"
    n = p.stat().st_size // (DIM * 2)
    h = np.memmap(p, dtype=np.float16, mode="r").reshape(n, DIM)
    if rows.max() >= n:
        raise ValueError(f"{p}: row {rows.max()} >= {n}")
    return np.asarray(h[rows], dtype=np.float32)


def load_sunny(path: Path) -> dict[int, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("error") or "times" not in d or "values" not in d:
                continue
            out[int(d["chart_id"])] = d
    return out


def load_chart_lengths(path: Path, split: str) -> dict[int, float]:
    if not path or not Path(path).exists():
        return {}
    df = pd.read_parquet(path)
    col = "is_" + split
    if col in df:
        df = df[df[col].astype(bool)]
    df = df.drop_duplicates("beatmap_id")
    return {int(b): float(nf) / 100.0 for b, nf in zip(df.beatmap_id, df.n_frames)}


def sample_charts(df: pd.DataFrame, max_charts: int, seed: int) -> list[int]:
    """Evenly spaced by Sunny star, so the sample spans difficulty."""
    g = df.groupby("beatmap_id", sort=False).agg(star=("sunny", "mean")).reset_index()
    g = g.sort_values(["star", "beatmap_id"], kind="stable").reset_index(drop=True)
    if len(g) <= max_charts:
        return g.beatmap_id.astype(int).tolist()
    # evenly spaced quantiles; include both ends
    pos = np.linspace(0, len(g) - 1, max_charts).round().astype(int)
    return g.beatmap_id.to_numpy(np.int64)[pos].tolist()


def sample_cores(g: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Stratify by core position so the sample covers the chart."""
    g = g.sort_values("t_ms", kind="stable")
    if len(g) <= k:
        return g
    # one random core from each of k equal-time bins
    order = np.argsort(g.t_ms.to_numpy(float), kind="stable")
    chunks = np.array_split(order, k)
    idx = [int(rng.choice(c)) for c in chunks if len(c)]
    return g.iloc[sorted(idx)]


# ------------------------------------------------------------------ descriptors
def _osu_notes(path: Path):
    try:
        from minacalc.prep import parse_osu
        notes, keycount = parse_osu(str(path))
        return notes, keycount
    except Exception:
        return None, None


def osu_descriptors(path: Path, t_ms: np.ndarray, core_sec: float = CORE_SEC):
    """Return (n, d) content descriptors for each core start in t_ms.

    Features: density, hold fraction, key histogram (4), chord fraction,
    jack fraction, note-interval mean/std, hand balance.
    """
    notes, keycount = _osu_notes(path)
    if not notes:
        return None
    times = np.array([n[0] for n in notes], dtype=float)  # seconds
    cols = np.array([n[1] for n in notes], dtype=int)
    holds = np.array([n[2] for n in notes], dtype=bool)
    nf = 8
    out = np.full((len(t_ms), nf), np.nan, np.float32)
    for r, t0 in enumerate(t_ms / 1000.0):
        a, b = t0, t0 + core_sec
        m = (times >= a) & (times < b)
        tt, cc, hh = times[m], cols[m], holds[m]
        if tt.size == 0:
            out[r, :] = 0.0
            continue
        density = tt.size / core_sec
        hold_frac = float(hh.mean())
        hist = np.bincount(cc, minlength=max(4, int(keycount or 4)))[:4].astype(float)
        hist = hist / max(hist.sum(), 1.0)
        # chord fraction: notes sharing a rounded start time
        rows = {}
        for ti, ci in zip(tt, cc):
            rows.setdefault(round(float(ti), 4), []).append(int(ci))
        chord_frac = float(np.mean([len(v) > 1 for v in rows.values()])) if rows else 0.0
        # jack fraction: same column within 150 ms
        jack = 0
        last = {}
        for ti, ci in zip(tt, cc):
            if ci in last and (ti - last[ci]) <= 0.150:
                jack += 1
            last[int(ci)] = float(ti)
        jack_frac = jack / max(tt.size - 1, 1)
        gaps = np.diff(tt) * 1000.0
        gap_mean = float(gaps.mean()) if gaps.size else 0.0
        gap_std = float(gaps.std()) if gaps.size else 0.0
        hand = float(np.mean(cc >= 2)) if keycount and keycount >= 4 else 0.5
        out[r] = [density, hold_frac, hist[0], hist[1], hist[2], hist[3],
                  chord_frac, jack_frac]
        # pack interval stats into the last two slots? keep 8 and add later
        out[r, 0] = density
        # store gap stats in separate arrays via a wider matrix
        # (handled by caller through a second return)
    # add gap stats as extra columns
    extra = np.zeros((len(t_ms), 3), np.float32)
    for r, t0 in enumerate(t_ms / 1000.0):
        a, b = t0, t0 + core_sec
        m = (times >= a) & (times < b)
        tt = times[m]
        gaps = np.diff(tt) * 1000.0
        extra[r, 0] = float(gaps.mean()) if gaps.size else 0.0
        extra[r, 1] = float(gaps.std()) if gaps.size else 0.0
        extra[r, 2] = float(np.mean(cols[m] >= 2)) if m.any() else 0.5
    out = np.concatenate([out, extra], axis=1)
    return out


def minacalc_scores(path: Path, t_ms: np.ndarray, core_sec: float = CORE_SEC):
    """MinaCalc-approx per-core difficulty: max over 6 dims x 2 hands, averaged
    over the 0.5 s intervals overlapping the core."""
    try:
        from minacalc.prep import load_chart
        from minacalc.core import aggregate_rows
    except Exception:
        return None
    try:
        ch = load_chart(str(path), backend="approx")
    except Exception:
        return None
    diffs = np.asarray(ch.diffs, dtype=float)  # (6,2,n_itv)
    n_itv = diffs.shape[-1]
    if n_itv == 0:
        return None
    flat = diffs.reshape(-1, n_itv)
    try:
        agg = aggregate_rows(flat)
    except Exception:
        agg = flat.max(axis=0)
    t = t_ms / 1000.0
    out = np.full(len(t), np.nan, np.float32)
    for r, t0 in enumerate(t):
        lo = int(math.floor(t0 / ch.interval))
        hi = int(math.ceil((t0 + core_sec) / ch.interval))
        lo = max(0, min(lo, n_itv - 1))
        hi = max(lo + 1, min(hi, n_itv))
        out[r] = float(np.mean(agg[lo:hi]))
    return out


# ------------------------------------------------------------------ pairing
def pair_frame(df: pd.DataFrame, within: np.ndarray, cross: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, ij in (("within", within), ("cross", cross)):
        if len(ij) == 0:
            continue
        i, j = ij[:, 0], ij[:, 1]
        rows.append(pd.DataFrame({
            "kind": name,
            "i": i, "j": j,
            "chart_i": df.beatmap_id.to_numpy()[i],
            "chart_j": df.beatmap_id.to_numpy()[j],
            "cos_h": df.cos_h.to_numpy()[i] if "cos_h" in df else np.nan,
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def add_pair_features(pairs: pd.DataFrame, df: pd.DataFrame, Hn: np.ndarray,
                      Dn: np.ndarray | None) -> pd.DataFrame:
    i, j = pairs.i.to_numpy(), pairs.j.to_numpy()
    pairs["cos_h"] = np.einsum("ij,ij->i", Hn[i], Hn[j])
    if Dn is not None:
        pairs["cos_desc"] = np.einsum("ij,ij->i", Dn[i], Dn[j])
    else:
        pairs["cos_desc"] = np.nan
    for col, new in [
        ("sunny", "dsun"), ("mina", "dmina"), ("d", "dd"),
        ("density", "ddensity"), ("pos", "dpos"), ("t_ms", "dt_ms"),
        ("chart_len", "dlen"),
    ]:
        if col not in df:
            continue
        v = df[col].to_numpy(float)
        pairs[new] = np.abs(v[i] - v[j])
    pairs["within"] = (pairs.chart_i.to_numpy() == pairs.chart_j.to_numpy()).astype(int)
    return pairs


def partial_rho(x, y, controls, mask=None):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if mask is not None:
        ok &= mask
    C = np.asarray(controls, float)
    if C.ndim == 1:
        C = C[:, None]
    ok &= np.isfinite(C).all(axis=1)
    if ok.sum() < 20:
        return float("nan")
    rx = rankdata(x[ok]); ry = rankdata(y[ok])
    C = np.c_[C[ok], np.ones(ok.sum())]
    bx, *_ = np.linalg.lstsq(C, rx, rcond=None)
    by, *_ = np.linalg.lstsq(C, ry, rcond=None)
    rx = rx - C @ bx; ry = ry - C @ by
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_rho(pairs: pd.DataFrame, xcol: str, ycol: str, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    x = pairs[xcol].to_numpy(float)
    y = pairs[ycol].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 20:
        return {"rho": float("nan"), "ci95": [float("nan"), float("nan")], "n_boot": 0}
    # fast chart-cluster bootstrap: weight each pair by the product of the
    # resampled multiplicities of its two charts
    ci = pairs.chart_i.to_numpy()
    cj = pairs.chart_j.to_numpy()
    charts = np.unique(np.r_[ci, cj])
    chart_to_idx = {int(c): k for k, c in enumerate(charts)}
    ci_idx = np.array([chart_to_idx[int(c)] for c in ci], dtype=np.int64)
    cj_idx = np.array([chart_to_idx[int(c)] for c in cj], dtype=np.int64)
    nc = len(charts)
    vals = []
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(np.float64)
        w = mult[ci_idx] * mult[cj_idx]
        m = ok & (w > 0)
        if m.sum() < 20:
            continue
        rho = spearmanr(x[m], y[m]).correlation
        if np.isfinite(rho):
            vals.append(float(rho))
    point = float(spearmanr(x[ok], y[ok]).correlation)
    if not vals:
        return {"rho": point, "ci95": [float("nan"), float("nan")], "n_boot": 0}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"rho": point, "ci95": [float(lo), float(hi)], "n_boot": len(vals)}


def retrieval_precision(Hn: np.ndarray, Dn: np.ndarray, k: int = 5,
                        top_frac: float = 0.25):
    n = len(Hn)
    if n < k + 2:
        return {"precision@k": float("nan"), "random": top_frac}
    ch = Hn @ Hn.T
    dc = Dn @ Dn.T
    np.fill_diagonal(ch, -np.inf)
    np.fill_diagonal(dc, -np.inf)
    hits = 0; total = 0
    for i in range(n):
        order = np.argpartition(-ch[i], k)[:k]
        # descriptor top quartile among all other cores
        thr = np.quantile(dc[i], 1.0 - top_frac)
        hits += int((dc[i, order] >= thr).sum())
        total += k
    return {"precision@k": hits / max(total, 1), "random": top_frac}


def main(argv=None) -> int:
    a = parse_args(argv)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.core_cache)
    idx = load_index(cache, a.split)
    sunny = load_sunny(Path(a.sunny))
    idx = idx[idx.beatmap_id.isin(sunny)].copy()
    if a.core_scores and Path(a.core_scores).exists():
        cs = pd.read_parquet(a.core_scores)
        cs = cs[["beatmap_id", "core_idx", "d", "s"]].drop_duplicates(["beatmap_id", "core_idx"])
        idx = idx.merge(cs, on=["beatmap_id", "core_idx"], how="left")
    else:
        idx["d"] = np.nan
        idx["s"] = np.nan
    lens = load_chart_lengths(Path(a.window_notes), a.split) if a.window_notes else {}
    # add sunny at core time
    idx["sunny"] = np.nan
    for cid, g in idx.groupby("beatmap_id", sort=False):
        s = sunny.get(int(cid))
        if s is None:
            continue
        t = np.asarray(s["times"], float); v = np.asarray(s["values"], float)
        ok = np.isfinite(t) & np.isfinite(v)
        if ok.sum() >= 2:
            idx.loc[g.index, "sunny"] = np.interp(g.t_ms.to_numpy(float), t[ok], v[ok])
    idx = idx[np.isfinite(idx.sunny)].copy()
    idx["chart_len"] = idx.beatmap_id.map(lens).fillna(
        idx.groupby("beatmap_id").t_ms.transform("max") + 600.0).astype(float)
    idx["pos"] = (idx.t_ms / idx.chart_len.clip(lower=1.0)).clip(0, 1)
    idx["density"] = idx.n_obj / CORE_SEC
    idx["n_per_obj"] = idx.n / idx.n_obj.clip(lower=1.0)
    idx["hold_frac"] = idx.hold_frac.fillna(0.0)

    charts = sample_charts(idx, a.max_charts, a.seed)
    parts = []
    for cid in charts:
        g = idx[idx.beatmap_id == cid]
        parts.append(sample_cores(g, a.cores_per_chart, rng))
    df = pd.concat(parts, ignore_index=True)
    H = load_h(cache, a.split, df.row.to_numpy(np.int64))
    Hn = H / np.linalg.norm(H, axis=1, keepdims=True).clip(min=1e-8)

    # descriptors: core stats + optional .osu
    base_cols = ["density", "hold_frac", "n_per_obj", "pos"]
    D = df[base_cols].to_numpy(np.float32)
    desc_names = list(base_cols)
    if a.osu_dir and Path(a.osu_dir).exists():
        osu_rows = []
        mina_all = []
        for cid, g in df.groupby("beatmap_id", sort=False):
            p = Path(a.osu_dir) / f"{int(cid)}.osu"
            if not p.exists():
                osu_rows.append(np.full((len(g), 11), np.nan, np.float32))
                mina_all.append(np.full(len(g), np.nan, np.float32))
                continue
            od = osu_descriptors(p, g.t_ms.to_numpy(float))
            if od is None:
                osu_rows.append(np.full((len(g), 11), np.nan, np.float32))
            else:
                osu_rows.append(od)
            if a.minacalc:
                ms = minacalc_scores(p, g.t_ms.to_numpy(float))
                mina_all.append(ms if ms is not None else np.full(len(g), np.nan, np.float32))
            else:
                mina_all.append(np.full(len(g), np.nan, np.float32))
        od = np.concatenate(osu_rows, axis=0)
        # keep columns with enough coverage
        keep = [k for k in range(od.shape[1]) if np.isfinite(od[:, k]).mean() > 0.8]
        if keep:
            od = od[:, keep]
            # standardize and append
            mu = np.nanmean(od, axis=0); sd = np.nanstd(od, axis=0) + 1e-6
            od = (od - mu) / sd
            od = np.nan_to_num(od, nan=0.0)
            D = np.concatenate([D, od], axis=1)
            desc_names += [f"osu_{k}" for k in keep]
        df["mina"] = np.concatenate(mina_all, axis=0)
    if "mina" not in df:
        df["mina"] = np.nan

    # standardize descriptors, normalize
    D = np.nan_to_num(D, nan=0.0)
    mu = D.mean(axis=0); sd = D.std(axis=0) + 1e-6
    Dn = (D - mu) / sd
    Dn = Dn / np.linalg.norm(Dn, axis=1, keepdims=True).clip(min=1e-8)

    df["cos_h"] = 0.0
    # pairs
    within = []
    for cid, g in df.groupby("beatmap_id", sort=False):
        ii = g.index.to_numpy()
        if len(ii) < 2:
            continue
        wlist = [(ii[x], ii[y]) for x in range(len(ii)) for y in range(x + 1, len(ii))]
        if len(wlist) > a.max_within_pairs_per_chart:
            sel = rng.choice(len(wlist), a.max_within_pairs_per_chart, replace=False)
            wlist = [wlist[t] for t in sel]
        within.extend(wlist)
    within = np.array(within, dtype=np.int64) if within else np.zeros((0, 2), np.int64)
    n_cross = a.n_cross_pairs
    ci = rng.integers(0, len(df), n_cross); cj = rng.integers(0, len(df), n_cross)
    keep = df.beatmap_id.to_numpy()[ci] != df.beatmap_id.to_numpy()[cj]
    cross = np.c_[ci[keep], cj[keep]]
    pairs = pair_frame(df, within, cross)
    pairs = add_pair_features(pairs, df, Hn, Dn)
    pairs.to_parquet(out / "pairs.parquet", index=False)
    df.to_parquet(out / "cores.parquet", index=False)

    # E1
    e1 = {}
    if np.isfinite(pairs.cos_desc).mean() > 0.5:
        e1["cos_h_vs_cos_desc"] = boot_rho(pairs, "cos_h", "cos_desc", a.n_boot, a.seed)
        e1["cos_h_vs_cos_desc_within"] = boot_rho(pairs[pairs.within == 1], "cos_h", "cos_desc", a.n_boot, a.seed)
        e1["cos_h_vs_cos_desc_cross"] = boot_rho(pairs[pairs.within == 0], "cos_h", "cos_desc", a.n_boot, a.seed)
        e1["retrieval"] = retrieval_precision(Hn, Dn, k=5, top_frac=0.25)
    else:
        e1["note"] = "no .osu descriptors; only core-index descriptors"

    # E2
    e2 = {}
    for y in ("dsun", "dmina", "dd"):
        if y not in pairs or not np.isfinite(pairs[y]).any():
            continue
        e2[y + "_raw"] = boot_rho(pairs, "cos_h", y, a.n_boot, a.seed)
        ctrl = np.c_[pairs.cos_desc.to_numpy(float), pairs.ddensity.to_numpy(float),
                     pairs.dpos.to_numpy(float), pairs.dlen.to_numpy(float)]
        e2[y + "_partial"] = {"rho": partial_rho(pairs.cos_h, pairs[y], ctrl),
                              "n": int(np.isfinite(pairs[y]).sum())}
    # matched pairs: same density decile, different Sunny
    if "dsun" in pairs and np.isfinite(pairs.dsun).mean() > 0.5:
        pairs["den_bin"] = pd.qcut(pairs.ddensity, 10, labels=False, duplicates="drop")
        mp = []
        for b, g in pairs.groupby("den_bin"):
            if len(g) < 50:
                continue
            lo = g.dsun.quantile(0.25); hi = g.dsun.quantile(0.75)
            mp.append({"den_bin": int(b), "n": len(g),
                       "cos_close_difficulty": float(g.loc[g.dsun <= lo, "cos_h"].mean()),
                       "cos_far_difficulty": float(g.loc[g.dsun >= hi, "cos_h"].mean())})
        e2["matched_same_density"] = mp
    # matched pairs: same Sunny bin, different density
    if "dsun" in pairs and np.isfinite(pairs.dsun).mean() > 0.5:
        pairs["sun_bin"] = pd.qcut(pairs.dsun, 10, labels=False, duplicates="drop")
        mp2 = []
        for b, g in pairs.groupby("sun_bin"):
            if len(g) < 50:
                continue
            lo = g.ddensity.quantile(0.25); hi = g.ddensity.quantile(0.75)
            mp2.append({"sun_bin": int(b), "n": len(g),
                        "cos_close_density": float(g.loc[g.ddensity <= lo, "cos_h"].mean()),
                        "cos_far_density": float(g.loc[g.ddensity >= hi, "cos_h"].mean())})
        e2["matched_same_difficulty"] = mp2

    # E3
    e3 = {}
    for name, mask in [
        ("within", pairs.within == 1), ("cross", pairs.within == 0),
    ]:
        if mask.sum() > 50:
            e3[name] = boot_rho(pairs[mask], "cos_h", "dsun", a.n_boot, a.seed)
    for name, q in [("short", 0.33), ("mid", 0.66), ("long", 1.0)]:
        lo = 0 if name == "short" else pairs.dlen.quantile(0.33 if name == "mid" else 0.66)
        hi = pairs.dlen.quantile(0.33) if name == "short" else (
            pairs.dlen.quantile(0.66) if name == "mid" else pairs.dlen.max())
        m = (pairs.dlen >= lo) & (pairs.dlen <= hi)
        if m.sum() > 100:
            e3["len_" + name] = boot_rho(pairs[m], "cos_h", "dsun", a.n_boot, a.seed)
    # PCA whitening
    X = Hn - Hn.mean(axis=0)
    # use SVD on a subsample for speed
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(64, X.shape[1])
    W = Vt[:k].T / (S[:k] / math.sqrt(max(len(X) - 1, 1)) + 1e-8)
    Hw = X @ W
    Hw = Hw / np.linalg.norm(Hw, axis=1, keepdims=True).clip(min=1e-8)
    pairs["cos_h_white"] = np.einsum("ij,ij->i", Hw[pairs.i.to_numpy()], Hw[pairs.j.to_numpy()])
    e3["pca_whiten"] = boot_rho(pairs, "cos_h_white", "dsun", a.n_boot, a.seed)
    e3["same_chart_vs_cross"] = {
        "within_mean_cos": float(pairs.loc[pairs.within == 1, "cos_h"].mean()),
        "cross_mean_cos": float(pairs.loc[pairs.within == 0, "cos_h"].mean()),
    }

    summary = {
        "args": vars(a), "n_charts": int(df.beatmap_id.nunique()), "n_cores": int(len(df)),
        "n_pairs": int(len(pairs)), "n_within": int((pairs.within == 1).sum()),
        "n_cross": int((pairs.within == 0).sum()),
        "descriptor_names": desc_names,
        "e1": e1, "e2": e2, "e3": e3,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    # csv helpers
    for name, rows in [("e1", [e1]), ("e2", [e2]), ("e3", [e3])]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
