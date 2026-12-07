#!/usr/bin/env python3
"""probe_content_dim -- how many dimensions of the frozen chart vector are used?

The chart vector is 512-d (mean of 16 s window vectors, L2, z-scored) and the
head is linear, so its effective rank for ranking is directly measurable: PCA
the train chart vectors, keep k components, refit the same Bradley-Terry head
and read the official test pair NLL.  If k=64 matches k=512, the 512-d hidden
state carries far less ranking information than its width suggests.

    python scripts/probe_content_dim.py \
        --out-dir results/d2v_e1_e3/h4c/a20d/content_dim/s1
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


def build_pairs(tab, pos):
    ii, jj, yy = [], [], []
    for _, g in tab.groupby("player_id", sort=False):
        idx = g.beatmap_id.map(pos).to_numpy(np.int64)
        lo = g["loss"].to_numpy(np.float64)
        tri = np.triu_indices(idx.size, 1)
        ii.append(idx[tri[0]]); jj.append(idx[tri[1]])
        a, b = lo[tri[0]], lo[tri[1]]
        yy.append(np.where(a < b, 1.0, np.where(a == b, 0.5, 0.0)))
    return (np.concatenate(ii).astype(np.int32), np.concatenate(jj).astype(np.int32),
            np.concatenate(yy).astype(np.float32))


def pair_nll(d, ia, ib, y, beta=1.0):
    u = beta * (d[ib].astype(np.float64) - d[ia].astype(np.float64))
    return float((np.logaddexp(0.0, u) - y * u).mean())


def fit_bt(X, ia, ib, y, lam):
    M = X.shape[0]
    rows = np.arange(y.size)

    def f(w):
        d = X @ w
        u = d[ib] - d[ia]
        nll = np.logaddexp(0.0, u) - y * u
        du = expit(u) - y
        gd = (np.bincount(ib, weights=du, minlength=M)
              - np.bincount(ia, weights=du, minlength=M)) / y.size
        return float(nll.mean()) + lam * float(w @ w), X.T @ gd + 2.0 * lam * w

    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                    options=dict(maxiter=300, gtol=1e-7, ftol=1e-12)).x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-cache", default="data/processed/h4c_a20d_window_vectors")
    ap.add_argument("--split-table", default="data/processed/step1_h4c_s1.parquet")
    ap.add_argument("--out-dir", default="results/d2v_e1_e3/h4c/a20d/content_dim/s1")
    ap.add_argument("--fit-pairs", type=int, default=4_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dims", default="16,32,64,128,256,512")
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
    print("[dim] charts %d/%d/%d" % (n_tr, len(ids["val"]), len(ids["test"])), flush=True)

    rows = np.array([store.row[int(c)] for c in all_ids])
    H = np.ascontiguousarray(store.h[rows])
    valid = store.valid[rows]
    del store, rows
    wv = valid.astype(np.float32)[..., None]
    v = (H * wv).sum(1) / np.maximum(wv.sum(1), 1.0)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    mu = v[:n_tr].mean(0); sd = v[:n_tr].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    X = ((v - mu) / sd).astype(np.float32)
    del H, valid, wv, v

    # PCA on train
    _, S, Vt = np.linalg.svd(X[:n_tr], full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    print("[dim] var explained @32/64/128/256: %s"
          % np.round(np.cumsum(var)[[31, 63, 127, 255]], 4).tolist(), flush=True)

    tr = splits["train"]
    items = tr.beatmap_id.map(pos).to_numpy(np.int64)
    loss = tr["loss"].to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    ia, ib, y, _ = sample_pairs(items, loss, groups, args.fit_pairs,
                                np.random.default_rng(args.seed))
    va_ia, va_ib, va_y = build_pairs(splits["val"], pos)
    te_ia, te_ib, te_y = build_pairs(splits["test"], pos)
    print("[dim] fit %d val %d test %d" % (y.size, va_y.size, te_y.size), flush=True)

    out = {"fit_pairs": int(y.size), "var_explained": var.cumsum().tolist(), "dims": {}}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for k in [int(x) for x in args.dims.split(",") if x]:
        t1 = time.time()
        Xk = (X @ Vt[:k].T).astype(np.float32)
        wk = fit_bt(Xk, ia, ib, y, args.lam)
        d = Xk @ wk
        r = minimize_scalar(lambda b: pair_nll(d, va_ia, va_ib, va_y, float(np.exp(b))),
                            bounds=(-3.0, 3.5), method="bounded")
        beta = float(np.exp(r.x))
        te = pair_nll(d, te_ia, te_ib, te_y, beta)
        out["dims"][str(k)] = {"test_nll": te, "val_nll": float(r.fun),
                               "beta": beta, "w_norm": float(np.linalg.norm(wk)),
                               "sec": round(time.time() - t1, 1)}
        print("[dim] k=%-3d test_nll=%.6f beta=%.4f |w|=%.2f (%.0fs)"
              % (k, te, beta, np.linalg.norm(wk), time.time() - t1), flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    (Path(args.out_dir) / "content_dim.json").write_text(
        json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: round(v["test_nll"], 6) for k, v in out["dims"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
