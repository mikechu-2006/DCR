#!/usr/bin/env python3
"""probe_threshold_pool -- Stage A for the per-token threshold pooling.

Reads the sparse token cache written by scripts/extract_token_states.py
(h.bin + index.parquet, only p_i>0 tokens) and fits the shared linear head

    d_i = w . h_i ,   x_c = max_k (S_k - delta * P_c) / W_k

with the active-set loop:

    noteweight init -> exact x/A at delta -> fixed-A convex logistic ->
    exact-loss acceptance -> L-BFGS polish

All 4M fit pairs, the val/test pair sets and the regulariser are shared across
delta and lambda, so the arms are a single-factor comparison.  The
noteweight arm (A = all scoring tokens) is the control.

Example (Stage A smoke, HPC login CPU):
    python scripts/probe_threshold_pool.py \
      --token-cache data/processed/h4c_a20d_token_states \
      --split-table data/processed/step1_h4c_s1.parquet \
      --deltas 0.035 --lams 1e-3 --fit-pairs 20000 \
      --limit-charts 100 --limit-pairs 20000 --max-outer 2 --polish-steps 5 \
      --out-dir /tmp/tp_stageA_smoke

Full Stage A:
    python scripts/probe_threshold_pool.py \
      --token-cache data/processed/h4c_a20d_token_states \
      --split-table data/processed/step1_h4c_s1.parquet \
      --deltas 0.01,0.02,0.035,0.05,0.1,0.2,1.0 --lams 1e-3,1e-2 \
      --fit-pairs 4001284 --max-outer 8 --polish-steps 30 \
      --out-dir results/d2v_e1_e3/h4c/a20d/threshold_probe/s1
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
sys.path.insert(0, str(ROOT / "scripts"))

# ------------------------------------------------------------------ pairs
def decode_offsets(n: int, offsets: np.ndarray):
    edge = 2 * n - 1
    disc = edge * edge - 8 * offsets.astype(np.float64)
    i = ((edge - np.sqrt(disc)) / 2.0).astype(np.int64)
    while True:
        before = i * (2 * n - i - 1) // 2
        bad = before > offsets
        if not bad.any():
            break
        i[bad] -= 1
    before = i * (2 * n - i - 1) // 2
    j = i + 1 + offsets - before
    return i, j


def sample_pairs(items, loss, groups, cap, rng):
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    c2 = sizes * (sizes - 1) // 2
    total = int(c2.sum())
    frac = (cap / total) if total else 0.0
    ii, jj, yy = [], [], []
    for p in range(len(groups)):
        n = int(sizes[p]); m = int(c2[p])
        if m == 0:
            continue
        take = min(m, max(1, int(round(m * frac))))
        off = np.sort(rng.choice(m, size=take, replace=False))
        a, b = decode_offsets(n, off)
        idx = groups[p]
        ia, ib = items[idx[a]], items[idx[b]]
        la, lb = loss[idx[a]], loss[idx[b]]
        y = np.where(la < lb, 1.0, np.where(la == lb, 0.5, 0.0))
        ii.append(ia.astype(np.int32)); jj.append(ib.astype(np.int32))
        yy.append(y.astype(np.float32))
    return (np.concatenate(ii), np.concatenate(jj), np.concatenate(yy), total)


def build_pairs(tab, pos):
    ii, jj, yy = [], [], []
    for _, g in tab.groupby("player_id", sort=False):
        idx = g.beatmap_id.map(pos).to_numpy(np.int64)
        lo = g["loss"].to_numpy(np.float64)
        tri = np.triu_indices(idx.size, 1)
        ii.append(idx[tri[0]]); jj.append(idx[tri[1]])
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


# ------------------------------------------------------------------ cache
def load_cache(root: Path, split: str, limit_charts: int = 0):
    d = root / split
    idx = pd.read_parquet(d / "index.parquet")
    h = np.memmap(d / "h.bin", dtype=np.float16, mode="r").reshape(-1, 512)
    bid = idx.beatmap_id.to_numpy(np.int64)
    change = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1]]) if len(bid) else np.zeros(0, np.int64)
    chart_ids = bid[change] if len(bid) else np.zeros(0, np.int64)
    ptr = np.r_[change, len(bid)].astype(np.int64)
    if limit_charts and len(chart_ids) > limit_charts:
        n = int(limit_charts)
        chart_ids = chart_ids[:n]
        ptr = ptr[: n + 1].copy()
        h = h[: ptr[-1]]
        idx = idx.iloc[: ptr[-1]]
    p = idx.p_i.to_numpy(np.float32)
    win = idx.window_idx.to_numpy(np.int32)
    return {
        "split": split, "h": h, "p": p, "win": win,
        "chart_ids": chart_ids.astype(np.int64),
        "ptr": ptr.astype(np.int64),
    }


# ------------------------------------------------------------- threshold
def threshold_np(d: np.ndarray, p: np.ndarray, delta: float):
    P = float(p.sum())
    if P <= 0:
        return 0.0, np.zeros(len(d), dtype=bool)
    order = np.argsort(-d, kind="stable")
    ds = d[order]
    ps = p[order]
    W = np.cumsum(ps)
    S = np.cumsum(ps * ds)
    with np.errstate(divide="ignore", invalid="ignore"):
        cand = (S - delta * P) / W
    cand = np.where(W > 0, cand, -np.inf)
    x = float(cand.max())
    return x, (p > 0) & (d > x)


def chart_scores(d, p, ptr, delta):
    C = len(ptr) - 1
    x = np.zeros(C, np.float64)
    acts = []
    for c in range(C):
        a, b = int(ptr[c]), int(ptr[c + 1])
        xc, act = threshold_np(d[a:b], p[a:b], delta)
        x[c] = xc
        acts.append(act)
    return x, acts


def score_charts(d, p, win, ptr, delta, chunk_windows=24):
    C = len(ptr) - 1
    out = np.zeros(C, np.float64)
    for c in range(C):
        a, b = int(ptr[c]), int(ptr[c + 1])
        blocks = win[a:b] // chunk_windows
        xs, ps = [], []
        for bl in np.unique(blocks):
            m = blocks == bl
            xc, _ = threshold_np(d[a:b][m], p[a:b][m], delta)
            xs.append(xc)
            ps.append(float(p[a:b][m].sum()))
        ps = np.asarray(ps)
        if ps.sum() > 0:
            out[c] = float(np.dot(xs, ps) / ps.sum())
    return out


# --------------------------------------------------------------- features
def noteweight_features(h, p, ptr):
    C = len(ptr) - 1
    X = np.zeros((C, 512), np.float32)
    for c in range(C):
        a, b = int(ptr[c]), int(ptr[c + 1])
        P = float(p[a:b].sum())
        if P > 0:
            X[c] = h[a:b].astype(np.float32).T @ p[a:b] / P
    return X


def active_features(h, p, ptr, acts, delta):
    C = len(ptr) - 1
    X = np.zeros((C, 512), np.float32)
    off = np.zeros(C, np.float32)
    for c in range(C):
        a, b = int(ptr[c]), int(ptr[c + 1])
        pa = p[a:b] * acts[c]
        PA = float(pa.sum())
        if PA > 0:
            X[c] = h[a:b].astype(np.float32).T @ pa / PA
            off[c] = -delta * float(p[a:b].sum()) / PA
    return X, off


# --------------------------------------------------------------- fitting
def fit_logistic(X, b, ia, ib, y, lam, maxiter=300):
    M = X.shape[0]
    N = float(max(1, len(y)))

    def f(w):
        z = X @ w + b
        u = z[ib] - z[ia]
        nll = np.logaddexp(0.0, u) - y * u
        du = (expit(u) - y) / N
        g = (np.bincount(ib, weights=du, minlength=M)
             - np.bincount(ia, weights=du, minlength=M))
        return float(nll.mean() + lam * float(w @ w)), X.T @ g + 2.0 * lam * w

    r = minimize(f, np.zeros(X.shape[1], np.float64), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    return r.x, float(r.fun)


def token_scores(h, w, chunk=2_000_000):
    M = h.shape[0]
    out = np.empty(M, np.float32)
    for a in range(0, M, chunk):
        b = min(M, a + chunk)
        out[a:b] = h[a:b].astype(np.float32) @ w
    return out


def exact_loss_grad(w, h, p, ptr, ia, ib, y, lam, delta):
    d = token_scores(h, w)
    x, acts = chart_scores(d, p, ptr, delta)
    u = x[ib] - x[ia]
    nll = np.logaddexp(0.0, u) - y * u
    du = (expit(u) - y) / float(len(y))
    g = (np.bincount(ib, weights=du, minlength=len(x))
         - np.bincount(ia, weights=du, minlength=len(x)))
    grad = 2.0 * lam * w
    for c in range(len(x)):
        gc = g[c]
        if gc == 0.0:
            continue
        a, b = int(ptr[c]), int(ptr[c + 1])
        pa = p[a:b] * acts[c]
        Z = float(pa.sum())
        if Z > 0:
            grad += (gc / Z) * (h[a:b].astype(np.float32).T @ pa)
    return float(nll.mean() + lam * float(w @ w)), grad


def exact_loss_only(w, h, p, ptr, ia, ib, y, lam, delta):
    d = token_scores(h, w)
    x, _ = chart_scores(d, p, ptr, delta)
    u = x[ib] - x[ia]
    nll = np.logaddexp(0.0, u) - y * u
    return float(nll.mean() + lam * float(w @ w))


# ------------------------------------------------------------------ main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token-cache", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--deltas", default="0.01,0.02,0.035,0.05,0.1,0.2,1.0")
    ap.add_argument("--lams", default="1e-3")
    ap.add_argument("--fit-pairs", type=int, default=4_001_284)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-outer", type=int, default=8)
    ap.add_argument("--polish-steps", type=int, default=30)
    ap.add_argument("--max-train-frames", type=int, default=38400)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        cache[s] = load_cache(Path(args.token_cache), s, args.limit_charts)
        print("[probe] cache %s charts=%d tokens=%d"
              % (s, len(cache[s]["chart_ids"]), len(cache[s]["p"])), flush=True)

    df = pd.read_parquet(args.split_table)
    tr = df[df.split == "train"].copy()
    # train charts are already filtered by the extractor; keep records on cache charts
    tr = tr[tr.beatmap_id.isin(set(int(c) for c in cache["train"]["chart_ids"]))]
    pos_tr = {int(c): i for i, c in enumerate(cache["train"]["chart_ids"])}
    items = tr.beatmap_id.map(pos_tr).to_numpy(np.int64)
    loss_tr = tr.loss.to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    cap = args.fit_pairs if not args.limit_pairs else min(args.fit_pairs, args.limit_pairs)
    ia, ib, y, total = sample_pairs(items, loss_tr, groups, cap,
                                    np.random.default_rng(args.seed))
    print("[probe] fit pairs %d / %d" % (len(y), total), flush=True)

    def pairs_for(split):
        pos = {int(c): i for i, c in enumerate(cache[split]["chart_ids"])}
        tab = df[df.split == split]
        tab = tab[tab.beatmap_id.isin(set(pos))]
        return build_pairs(tab, pos)

    va = pairs_for("val") if "val" in cache else None
    te = pairs_for("test") if "test" in cache else None

    results = {"fit_pairs": int(len(y)), "lam": None,
               "val_pairs": int(len(va[2])) if va else 0,
               "test_pairs": int(len(te[2])) if te else 0,
               "delta_grid": args.deltas, "lams": args.lams, "pools": {}}
    iter_log = open(out_dir / "iterations.jsonl", "a", encoding="utf-8")

    for lam in [float(x) for x in args.lams.split(",") if x.strip()]:
        Xnw = noteweight_features(cache["train"]["h"], cache["train"]["p"],
                                  cache["train"]["ptr"])
        w_nw, obj_nw = fit_logistic(Xnw, np.zeros(len(Xnw)), ia, ib, y, lam)
        print("[probe] lam=%g noteweight obj=%.5f |w|=%.3f"
              % (lam, obj_nw, np.linalg.norm(w_nw)), flush=True)

        def score_arm(split, w, kind):
            c = cache[split]
            d = token_scores(c["h"], w)
            if kind == "noteweight":
                out = []
                for ch in range(len(c["ptr"]) - 1):
                    a, b = int(c["ptr"][ch]), int(c["ptr"][ch + 1])
                    P = float(c["p"][a:b].sum())
                    out.append(float(np.dot(c["p"][a:b], d[a:b]) / P) if P > 0 else 0.0)
                return np.asarray(out)
            return score_charts(d, c["p"], c["win"], c["ptr"], kind)

        nw_name = "noteweight_l%g" % lam
        d_val = score_arm("val", w_nw, "noteweight") if "val" in cache else None
        d_te = score_arm("test", w_nw, "noteweight") if "test" in cache else None
        beta, val_nll = fit_beta(d_val, va[0], va[1], va[2]) if va else (1.0, float("nan"))
        te_nll = pair_nll(d_te, te[0], te[1], te[2], beta) if te else float("nan")
        rec = {"fit_obj": float(obj_nw), "beta": float(beta), "val_nll": float(val_nll),
               "test_nll": float(te_nll), "w_norm": float(np.linalg.norm(w_nw)),
               "sec": round(time.time() - t_all, 1)}
        results["pools"][nw_name] = rec
        np.save(out_dir / f"w_{nw_name}.npy", w_nw.astype(np.float32))
        pd.DataFrame({"beatmap_id": cache["test"]["chart_ids"],
                      "d": d_te}).to_parquet(out_dir / f"d_{nw_name}_test.parquet", index=False)
        print("[probe] %-18s val=%.6f test=%.6f beta=%.4f"
              % (nw_name, val_nll, te_nll, beta), flush=True)

        deltas = [float(x) for x in args.deltas.split(",") if x.strip()] + [10.0]
        for delta in deltas:
            t0 = time.time()
            w = w_nw.copy()
            for it in range(args.max_outer):
                d_tr = token_scores(cache["train"]["h"], w)
                x, acts = chart_scores(d_tr, cache["train"]["p"], cache["train"]["ptr"], delta)
                X, off = active_features(cache["train"]["h"], cache["train"]["p"],
                                         cache["train"]["ptr"], acts, delta)
                w_new, _ = fit_logistic(X, off, ia, ib, y, lam)
                loss_old = exact_loss_only(w, cache["train"]["h"], cache["train"]["p"],
                                           cache["train"]["ptr"], ia, ib, y, lam, delta)
                d_new = token_scores(cache["train"]["h"], w_new)
                loss_new = exact_loss_only(w_new, cache["train"]["h"], cache["train"]["p"],
                                           cache["train"]["ptr"], ia, ib, y, lam, delta)
                if loss_new <= loss_old:
                    w = w_new
                else:
                    w = 0.5 * w + 0.5 * w_new
                    d_new = token_scores(cache["train"]["h"], w)
                    loss_new = exact_loss_only(w, cache["train"]["h"], cache["train"]["p"],
                                               cache["train"]["ptr"], ia, ib, y, lam, delta)
                iter_log.write(json.dumps({"delta": delta, "lam": lam, "outer": it,
                                           "loss_old": float(loss_old), "loss_new": float(loss_new),
                                           "w_norm": float(np.linalg.norm(w))}) + "\n")
                iter_log.flush()
                # active-set stability
                x2, acts2 = chart_scores(d_new, cache["train"]["p"], cache["train"]["ptr"], delta)
                changed = sum(int((acts[i] != acts2[i]).sum()) for i in range(len(acts)))
                if changed == 0:
                    break
            d_tr = token_scores(cache["train"]["h"], w)
            if args.polish_steps > 0:
                r = minimize(lambda ww: exact_loss_grad(ww, cache["train"]["h"],
                                                        cache["train"]["p"], cache["train"]["ptr"],
                                                        ia, ib, y, lam, delta),
                             w, jac=True, method="L-BFGS-B",
                             options=dict(maxiter=args.polish_steps, gtol=1e-7, ftol=1e-12))
                w = r.x
            name = "tp_d%03d_l%g" % (int(round(delta * 1000)), lam)
            d_val = score_arm("val", w, delta) if "val" in cache else None
            d_te = score_arm("test", w, delta) if "test" in cache else None
            beta, val_nll = fit_beta(d_val, va[0], va[1], va[2]) if va else (1.0, float("nan"))
            te_nll = pair_nll(d_te, te[0], te[1], te[2], beta) if te else float("nan")
            rec = {"fit_obj": float(exact_loss_only(w, cache["train"]["h"],
                                                    cache["train"]["p"], cache["train"]["ptr"],
                                                    ia, ib, y, lam, delta)),
                   "beta": float(beta), "val_nll": float(val_nll), "test_nll": float(te_nll),
                   "w_norm": float(np.linalg.norm(w)), "sec": round(time.time() - t0, 1)}
            results["pools"][name] = rec
            np.save(out_dir / f"w_{name}.npy", w.astype(np.float32))
            pd.DataFrame({"beatmap_id": cache["test"]["chart_ids"],
                          "d": d_te}).to_parquet(out_dir / f"d_{name}_test.parquet", index=False)
            print("[probe] %-18s val=%.6f test=%.6f beta=%.4f |w|=%.3f (%.0fs)"
                  % (name, val_nll, te_nll, beta, rec["w_norm"], rec["sec"]), flush=True)

    iter_log.close()
    results["elapsed_sec"] = round(time.time() - t_all, 1)
    (out_dir / "pool_ablation.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(results["pools"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
