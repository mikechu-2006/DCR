#!/usr/bin/env python3
"""probe_pool_ablation -- does mean pooling over 16 s windows dilute difficulty?

All variants are the same frozen a20d window vectors, the same Bradley-Terry fit
on sampled train pairs and the same official test pairs (3,517,875).  What
changes is only how the per-window vectors become one chart score:

    meanl2       mean of windows, L2, then z-score   (official Linear arm)
    nonemptyl2   mean over windows with >=1 note, L2, z-score
    mean         mean of windows, z-score
    nonempty     mean over note-bearing windows, z-score
    max          max over window scores              (MIL / hardest window)
    top2, top3   mean of the top-k window scores
    noteweight   ACC-weighted mean: weight each window by n_notes, z-score
    noteweightl2 noteweight followed by L2
    sqrtnoteweight, sqrtnoteweightl2
                 weight by sqrt(n_notes); a concavity control
    noteweight2, noteweight2l2
                 weight by n_notes**2; a concentration control (alpha=2)
    shufflenote, shufflenotel2
                 placebo: permute n_notes across the chart's active windows,
                 preserving the weight multiset but decoupling it from content
    frameweight, frameweightl2
                 weight by valid frames; the duration-weighted mean used by
                 scripts/step2_chart_encoder.py::encode (100 Hz vs its 50 Hz
                 valid_out differs by at most the (n+1)//2 rounding)

noteweight is the "aggregate time segments by note volume" arm.  In osu!mania
each note contributes one judgement to ACC, so window w's share of the chart's
ACC is n_notes(w) / sum_w n_notes(w).  For a linear head this is exactly the
note-share-weighted average of the per-window scores; the L2 variant keeps the
same normalisation as the official Linear arm.  Every variant uses the same
frozen window vectors, the same fit pairs and the same test pairs, so the only
changed item is the pooling.

max/top-k are convex in w (max of linear functions), so the same L-BFGS fit
applies and its gradient only touches the selected windows.  This is the
pooling identity behind the mean arm:  mean_pool + linear head == average of
per-window linear scores.

    python scripts/probe_pool_ablation.py \
        --rest-windows data/processed/h4c_a20d_window_notes.parquet \
        --out-dir results/d2v_e1_e3/h4c/a20d/pool_ablation_frame/s1 \
        --pools meanl2,frameweight,frameweightl2,noteweight,noteweightl2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from add_external_arms import sample_pairs  # noqa: E402
from d2v_main.window_cache import WindowVectorStore  # noqa: E402


def build_pairs(tab: pd.DataFrame, pos: dict):
    ii, jj, yy = [], [], []
    for _, g in tab.groupby("player_id", sort=False):
        idx = g.beatmap_id.map(pos).to_numpy(np.int64)
        lo = g["loss"].to_numpy(np.float64)
        tri = np.triu_indices(idx.size, 1)
        ii.append(idx[tri[0]])
        jj.append(idx[tri[1]])
        a, b = lo[tri[0]], lo[tri[1]]
        yy.append(np.where(a < b, 1.0, np.where(a == b, 0.5, 0.0)))
    return (np.concatenate(ii).astype(np.int32),
            np.concatenate(jj).astype(np.int32),
            np.concatenate(yy).astype(np.float32))


def pair_nll(d, ia, ib, y, beta=1.0):
    u = beta * (d[ib].astype(np.float64) - d[ia].astype(np.float64))
    return float((np.logaddexp(0.0, u) - y * u).mean())


def fit_beta(d, ia, ib, y):
    r = minimize_scalar(lambda b: pair_nll(d, ia, ib, y, float(np.exp(b))),
                        bounds=(-3.0, 3.5), method="bounded")
    return float(np.exp(r.x)), float(r.fun)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-cache", default="data/processed/h4c_a20d_window_vectors")
    ap.add_argument("--split-table", default="data/processed/step1_h4c_s1.parquet")
    ap.add_argument("--rest-windows", default="/tmp/rest_windows.parquet")
    ap.add_argument("--out-dir", default="results/d2v_e1_e3/h4c/a20d/pool_ablation/s1")
    ap.add_argument("--fit-pairs", type=int, default=4_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pools",
                    default="meanl2,nonemptyl2,mean,nonempty,max,top2,top3,"
                            "noteweight,noteweightl2,sqrtnoteweight,sqrtnoteweightl2")
    args = ap.parse_args()

    t0 = time.time()
    dim = 512
    store = WindowVectorStore.load(
        [Path(args.window_cache) / f"{s}.parquet" for s in ("train", "val", "test")],
        dim, max_windows=24)
    df = pd.read_parquet(args.split_table)
    df = df[df.beatmap_id.isin(set(store.row))]
    splits = {s: df[df.split == s].copy() for s in ("train", "val", "test")}
    ids = {s: sorted(splits[s].beatmap_id.unique().tolist()) for s in splits}
    all_ids = ids["train"] + ids["val"] + ids["test"]
    pos = {int(c): i for i, c in enumerate(all_ids)}
    n_tr = len(ids["train"])
    M = len(all_ids)
    print("[ablate] charts train/val/test = %d/%d/%d"
          % (n_tr, len(ids["val"]), len(ids["test"])), flush=True)

    rows = np.array([store.row[int(c)] for c in all_ids])
    H = np.ascontiguousarray(store.h[rows])          # raw window vectors
    valid = store.valid[rows].copy()
    del store, rows

    rw = pd.read_parquet(args.rest_windows)
    rw = rw[rw.window_idx < 24]
    mi = np.array([pos.get(int(b), -1) for b in rw.beatmap_id.to_numpy(np.int64)])
    keep = mi >= 0
    notes = np.zeros((M, 24), np.float32)
    notes[mi[keep], rw.window_idx.to_numpy(np.int64)[keep]] = \
        rw.n_notes.to_numpy(np.float32)[keep]
    notes = np.where(valid, notes, 0.0)
    if "valid_frames" in rw.columns:
        vframes = np.zeros((M, 24), np.float32)
        vframes[mi[keep], rw.window_idx.to_numpy(np.int64)[keep]] = \
            rw.valid_frames.to_numpy(np.float32)[keep]
        vframes = np.where(valid, vframes, 0.0)
    else:
        vframes = valid.astype(np.float32)
    active = valid & (notes > 0)
    print("[ablate] windows %d valid %d note-bearing %d (%.2f%% of valid) "
          "notes/active-window mean=%.1f p95=%.1f max=%.0f"
          % (valid.size, valid.sum(), active.sum(),
             100.0 * active.sum() / max(1, valid.sum()),
             notes[active].mean() if active.any() else 0.0,
             np.percentile(notes[active], 95) if active.any() else 0.0,
             notes.max()), flush=True)

    # ---- pooled chart vectors (raw), then z-score with train statistics
    wv = valid.astype(np.float32)[..., None]
    av = active.astype(np.float32)[..., None]
    raw = {}
    raw["mean"] = (H * wv).sum(1) / np.maximum(wv.sum(1), 1.0)
    s_act = (H * av).sum(1)
    n_act = av.sum(1)
    raw["nonempty"] = np.where(n_act > 0, s_act / np.maximum(n_act, 1.0), raw["mean"])
    del s_act, wv, av

    # ---- ACC-share pooling: window weight = its note count (one judgement
    # per note in osu!mania).  For a linear head this is the note-share-
    # weighted average of the per-window scores.
    nw = np.where(active, notes, 0.0)
    nsum = nw.sum(1, keepdims=True)
    raw["noteweight"] = np.where(nsum > 0,
                                 (H * nw[..., None]).sum(1) / np.maximum(nsum, 1.0),
                                 raw["mean"]).astype(np.float32)
    sw = np.sqrt(nw)
    ssum = sw.sum(1, keepdims=True)
    raw["sqrtnoteweight"] = np.where(ssum > 0,
                                     (H * sw[..., None]).sum(1) / np.maximum(ssum, 1e-12),
                                     raw["mean"]).astype(np.float32)
    nw2 = nw * nw
    nsum2 = nw2.sum(1, keepdims=True)
    raw["noteweight2"] = np.where(nsum2 > 0,
                                  (H * nw2[..., None]).sum(1) / np.maximum(nsum2, 1e-12),
                                  raw["mean"]).astype(np.float32)
    del nw2, nsum2

    # Placebo: same multiset of weights, but the weight-content alignment is
    # destroyed by permuting n_notes across each chart's active windows.
    pnotes = np.zeros_like(notes)
    prng = np.random.default_rng(args.seed + 991)
    for i in range(M):
        idx = np.flatnonzero(active[i])
        if idx.size:
            pnotes[i, idx] = notes[i, prng.permutation(idx)]
    pn = np.where(active, pnotes, 0.0)
    psum = pn.sum(1, keepdims=True)
    raw["shufflenote"] = np.where(psum > 0,
                                  (H * pn[..., None]).sum(1) / np.maximum(psum, 1e-12),
                                  raw["mean"]).astype(np.float32)
    del pnotes, pn, psum
    del nw, sw, nsum, ssum

    # Duration-weighted mean used by step2_chart_encoder.encode: weight each
    # window by its valid frames (all 16 s except the last window).
    vsum = vframes.sum(1, keepdims=True)
    raw["frameweight"] = np.where(vsum > 0,
                                   (H * vframes[..., None]).sum(1) / np.maximum(vsum, 1e-12),
                                   raw["mean"]).astype(np.float32)
    del vframes, vsum

    for k in list(raw):
        if k.endswith("l2"):
            continue
        v = raw[k]
        raw[k + "l2"] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    pooled = {}
    for k, v in raw.items():
        mu = v[:n_tr].mean(0)
        sd = v[:n_tr].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        pooled[k] = ((v - mu) / sd).astype(np.float32)

    # ---- per-window z-score for the nonlinear pools (affine, argmax-preserving)
    mu_w = H[:n_tr][valid[:n_tr]].mean(0)
    sd_w = H[:n_tr][valid[:n_tr]].std(0)
    sd_w = np.where(sd_w > 0, sd_w, 1.0)
    Hz = ((H - mu_w) / sd_w).astype(np.float32)
    del H, raw

    tr = splits["train"]
    items = tr.beatmap_id.map(pos).to_numpy(np.int64)
    loss = tr["loss"].to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    ia, ib, y, total = sample_pairs(items, loss, groups, args.fit_pairs,
                                    np.random.default_rng(args.seed))
    va_ia, va_ib, va_y = build_pairs(splits["val"], pos)
    te_ia, te_ib, te_y = build_pairs(splits["test"], pos)
    print("[ablate] fit pairs %d / %d | val %d | test %d"
          % (len(y), total, len(va_y), len(te_y)), flush=True)

    row_i = np.arange(M)
    out = {"fit_pairs": int(len(y)), "val_pairs": int(len(va_y)),
           "test_pairs": int(len(te_y)), "lam": args.lam, "pools": {}}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    for pool in [p for p in args.pools.split(",") if p]:
        t1 = time.time()
        k = {"max": 1, "top2": 2, "top3": 3}.get(pool, 0)
        Xeff = pooled.get(pool)

        def scorer(w, Xeff=Xeff, k=k):
            if Xeff is not None:
                return Xeff @ w, Xeff
            S = (Hz @ w.astype(np.float32)).astype(np.float64)
            mx = np.where(valid, S, -np.inf).max(1, keepdims=True)
            S = np.where(valid, S, mx)          # pad missing windows with the max
            if k == 1:
                sel = S.argmax(1)
                return S[row_i, sel], Hz[row_i, sel]
            part = np.argpartition(-S, k - 1, axis=1)[:, :k]
            return S[row_i[:, None], part].mean(1), Hz[row_i[:, None], part].mean(1)

        def f(w):
            d, Xs = scorer(w)
            u = d[ib] - d[ia]
            nll = np.logaddexp(0.0, u) - y * u
            du = expit(u) - y
            gd = (np.bincount(ib, weights=du, minlength=M)
                  - np.bincount(ia, weights=du, minlength=M)) / len(y)
            return float(nll.mean()) + args.lam * float(w @ w), Xs.T @ gd + 2.0 * args.lam * w

        r = minimize(f, np.zeros(dim, np.float64), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=300, gtol=1e-7, ftol=1e-12))
        w = r.x
        d, _ = scorer(w)
        beta, val_nll = fit_beta(d, va_ia, va_ib, va_y)
        te_nll = pair_nll(d, te_ia, te_ib, te_y, beta)
        rec = {"fit_obj": float(r.fun), "beta": beta, "val_nll": val_nll,
               "test_nll": te_nll, "w_norm": float(np.linalg.norm(w)),
               "sec": round(time.time() - t1, 1)}
        out["pools"][pool] = rec
        print("[ablate] %-10s test_nll=%.6f val=%.6f beta=%.4f |w|=%.2f (%.0fs)"
              % (pool, te_nll, val_nll, beta, rec["w_norm"], rec["sec"]), flush=True)
        np.save(Path(args.out_dir) / f"w_{pool}.npy", w.astype(np.float32))
        pd.DataFrame({"beatmap_id": ids["test"],
                      "d": d[[pos[c] for c in ids["test"]]]}).to_parquet(
            Path(args.out_dir) / f"d_{pool}_test.parquet", index=False)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    (Path(args.out_dir) / "pool_ablation.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
