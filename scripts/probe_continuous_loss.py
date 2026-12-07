#!/usr/bin/env python3
"""probe_continuous_loss -- compare BT sign vs continuous loss-difference training.

Single-factor experiment on the core-level E2 model:
  x_C = A(d_i + s_i),  d_i = w^T h_i
with A in {mean, threshold}, s in {none, e2}, and the loss in
{bt, gauss, huber}.  The evaluation is always the same rank-v1-style pair NLL:
beta is fitted on val and frozen for test.

Targets (repo loss convention: loss = log(1-ACC), higher = harder):
  y_log = loss_b - loss_a
  y_acc = exp(loss_b) - exp(loss_a)   (= ACC_a - ACC_b; higher = b harder)

Note: if you use l = -log(1-ACC) (positive, higher = easier), the sign is
flipped; this script uses the repo loss and the sign above.

Arms:
  b0   mean      BT      s=none
  t0   mean      gauss   s=none
  t0h  mean      huber   s=none
  b2   threshold BT      s=e2
  t2   threshold gauss   s=e2
  t2h  threshold huber   s=e2
  t2a  threshold gauss   s=e2, target=acc

Example (smoke):
  python scripts/probe_continuous_loss.py \
    --core-cache data/processed/h4c_a20d_core_states \
    --split-table data/processed/step1_h4c_s1.parquet \
    --fit-pairs 20000 --limit-charts 100 --max-outer 2 --polish-steps 5 \
    --out-dir /tmp/cont_smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import probe_history_core as phc  # noqa: E402
import probe_threshold_pool as ptp  # noqa: E402

ARM_CFG = {
    "b0":  dict(agg="mean",      loss="bt",    s="none", target="logloss"),
    "t0":  dict(agg="mean",      loss="gauss", s="none", target="logloss"),
    "t0h": dict(agg="mean",      loss="huber", s="none", target="logloss"),
    "b2":  dict(agg="threshold", loss="bt",    s="e2",   target="logloss"),
    "t2":  dict(agg="threshold", loss="gauss", s="e2",   target="logloss"),
    "t2h": dict(agg="threshold", loss="huber", s="e2",   target="logloss"),
    "t2a": dict(agg="threshold", loss="gauss", s="e2",   target="acc"),
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core-cache", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--arms", default="b0,t0,t0h,b2,t2,t2h,t2a")
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--delta", type=float, default=0.035)
    ap.add_argument("--kappa", type=float, default=3.0)
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--f-rest", type=float, default=0.0)
    ap.add_argument("--max-outer", type=int, default=6)
    ap.add_argument("--polish-steps", type=int, default=20)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--limit-eval-charts", type=int, default=0)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def huber(x, delta):
    a = np.abs(x)
    return np.where(a <= delta, 0.5 * x * x, delta * (a - 0.5 * delta))


def sample_pairs_cont(items, loss, groups, cap, rng):
    """Same sampling as ptp.sample_pairs, plus row-loss differences.

    Returns ia, ib, y_sign, y_log, y_acc, total.
    ia/ib are chart positions; y_log = loss[ib] - loss[ia].
    """
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    c2 = sizes * (sizes - 1) // 2
    total = int(c2.sum())
    frac = (cap / total) if total else 0.0
    ii, jj, ys, yl, ya = [], [], [], [], []
    for p in range(len(groups)):
        n = int(sizes[p])
        m = int(c2[p])
        if m == 0:
            continue
        take = min(m, max(1, int(round(m * frac))))
        off = np.sort(rng.choice(m, size=take, replace=False))
        a, b = ptp.decode_offsets(n, off)
        idx = groups[p]
        ia = items[idx[a]].astype(np.int64)
        ib = items[idx[b]].astype(np.int64)
        la = loss[idx[a]].astype(np.float64)
        lb = loss[idx[b]].astype(np.float64)
        y = np.where(la < lb, 1.0, np.where(la == lb, 0.5, 0.0))
        ii.append(ia.astype(np.int32))
        jj.append(ib.astype(np.int32))
        ys.append(y.astype(np.float32))
        yl.append((lb - la).astype(np.float32))
        ya.append((np.exp(lb) - np.exp(la)).astype(np.float32))
    return (np.concatenate(ii), np.concatenate(jj),
            np.concatenate(ys), np.concatenate(yl), np.concatenate(ya), total)


def mean_features(h, p, s, ptr):
    C = len(ptr) - 1
    X = np.zeros((C, 512), np.float32)
    off = np.zeros(C, np.float32)
    for c in range(C):
        a, b = int(ptr[c]), int(ptr[c + 1])
        P = float(p[a:b].sum())
        if P > 0:
            X[c] = h[a:b].astype(np.float32).T @ p[a:b] / P
            off[c] = float((s[a:b] * p[a:b]).sum() / P)
    return X, off


def chart_scores_arm(w, s, cores, delta, agg):
    return phc.score_arm(w, s, cores, delta, agg)


def exact_loss_grad(w, cores, s, ia, ib, ysign, yt, loss, lam, delta, agg, hd,
                    beta=1.0, sy=1.0, need_grad=True):
    h, p, ptr = cores["h"], cores["p"], cores["ptr"]
    d = ptp.token_scores(h, w).astype(np.float64)
    r = d + s
    if agg == "mean":
        num = np.add.reduceat(p * r, ptr[:-1])
        den = np.add.reduceat(p, ptr[:-1])
        x = num / np.maximum(den, 1e-12)
        acts = None
        X = phc.chart_mean(h, p, ptr)
        off = np.zeros(len(x), np.float64)
        for c in range(len(x)):
            a, b = int(ptr[c]), int(ptr[c + 1])
            P = float(p[a:b].sum())
            if P > 0:
                off[c] = float((s[a:b] * p[a:b]).sum() / P)
    else:
        x, acts = ptp.chart_scores(r, p, ptr, delta)
        X, off = phc.active_features_s(h, p, ptr, acts, delta, s)

    u = x[ib] - x[ia]
    n = float(len(u))
    if loss == "bt":
        val = (np.logaddexp(0.0, u) - ysign * u).mean()
        du = (expit(u) - ysign) / n
    elif loss == "gauss":
        res = (yt - beta * u) / sy
        val = float(np.mean(res * res))
        du = -2.0 * res * beta / (sy * n)
    elif loss == "huber":
        res = (yt - beta * u) / sy
        val = float(np.mean(huber(res, hd)))
        du = -np.clip(res, -hd, hd) * beta / (sy * n)
    else:
        raise ValueError(loss)
    val += lam * float(w @ w)

    if not need_grad:
        return float(val), None

    g = (np.bincount(ib, weights=du, minlength=len(x))
         - np.bincount(ia, weights=du, minlength=len(x)))
    if agg == "mean":
        grad = X.T @ g + 2.0 * lam * w
    else:
        grad = 2.0 * lam * w
        for c in range(len(x)):
            gc = g[c]
            if gc == 0.0:
                continue
            a, b = int(ptr[c]), int(ptr[c + 1])
            pa = p[a:b] * acts[c]
            Z = float(pa.sum())
            if Z > 0:
                grad = grad + (gc / Z) * (h[a:b].astype(np.float32).T @ pa)
    return float(val), grad


def solve_convex(X, off, ia, ib, ysign, yt, loss, lam, hd, beta=1.0, sy=1.0):
    M = X.shape[0]
    N = float(max(1, len(ysign)))
    if loss == "bt":
        return ptp.fit_logistic(X, off, ia, ib, ysign, lam)

    def f(w):
        u = (X[ib] - X[ia]) @ w + (off[ib] - off[ia])
        if loss == "gauss":
            res = (yt - beta * u) / sy
            val = float(np.mean(res * res) + lam * float(w @ w))
            du = -2.0 * res * beta / (sy * N)
        else:
            res = (yt - beta * u) / sy
            val = float(np.mean(huber(res, hd)) + lam * float(w @ w))
            du = -np.clip(res, -hd, hd) * beta / (sy * N)
        g = (np.bincount(ib, weights=du, minlength=M)
             - np.bincount(ia, weights=du, minlength=M))
        return val, X.T @ g + 2.0 * lam * w

    r = minimize(f, np.zeros(X.shape[1], np.float64), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=300, gtol=1e-7, ftol=1e-12))
    return r.x, float(r.fun)


def fit_arm(w0, cores, s, ia, ib, ysign, yt, loss, lam, delta, agg,
            max_outer, polish, hd, beta=1.0, sy=1.0):
    w = w0.copy()
    hist = []
    for it in range(max_outer):
        d = ptp.token_scores(cores["h"], w).astype(np.float64)
        r = d + s
        if agg == "mean":
            acts = np.ones(len(r), dtype=bool)
            X, off = mean_features(cores["h"], cores["p"], s, cores["ptr"])
        else:
            _, acts = ptp.chart_scores(r, cores["p"], cores["ptr"], delta)
            X, off = phc.active_features_s(cores["h"], cores["p"], cores["ptr"],
                                           acts, delta, s)
        w_new, _ = solve_convex(X, off, ia, ib, ysign, yt, loss, lam, hd, beta, sy)
        l_old, _ = exact_loss_grad(w, cores, s, ia, ib, ysign, yt, loss, lam,
                                   delta, agg, hd, beta, sy, need_grad=False)
        l_new, _ = exact_loss_grad(w_new, cores, s, ia, ib, ysign, yt, loss, lam,
                                   delta, agg, hd, beta, sy, need_grad=False)
        if l_new <= l_old:
            w = w_new
        else:
            w_half = 0.5 * w + 0.5 * w_new
            l_half, _ = exact_loss_grad(w_half, cores, s, ia, ib, ysign, yt, loss,
                                        lam, delta, agg, hd, beta, sy, need_grad=False)
            if l_half < l_old:
                w = w_half
            else:
                hist.append({"outer": it, "loss": l_old, "stop": "no_descent"})
                break
        if agg == "mean":
            changed = 0
        else:
            r2 = ptp.token_scores(cores["h"], w).astype(np.float64) + s
            _, acts2 = ptp.chart_scores(r2, cores["p"], cores["ptr"], delta)
            changed = int(sum((acts[c] != acts2[c]).sum() for c in range(len(acts))))
        hist.append({"outer": it, "loss": float(l_new), "changed": changed})
        if changed == 0:
            break

    if polish > 0:
        r = minimize(lambda ww: exact_loss_grad(ww, cores, s, ia, ib, ysign, yt,
                                                loss, lam, delta, agg, hd, beta, sy,
                                                need_grad=True),
                     w, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=polish, gtol=1e-7, ftol=1e-12))
        w = r.x
        hist.append({"polish": float(r.fun), "nit": int(r.nit)})
    return w, hist


def make_s(kind, cores, w0, args):
    if kind == "none":
        return np.zeros(len(cores["p"]), np.float64)
    d0 = ptp.token_scores(cores["h"], w0).astype(np.float64)
    return phc.s_e2(cores, d0, args.kappa, args.tau, args.f_rest)


def target_beta(w0, cores, s, ia, ib, yt, agg, delta):
    x0 = chart_scores_arm(w0, s, cores, delta, agg)
    u0 = x0[ib].astype(np.float64) - x0[ia].astype(np.float64)
    sy = float(np.std(yt)); su = float(np.std(u0))
    return sy / su if su > 1e-12 and sy > 1e-12 else 1.0


def diag_arm(w, s, cores, delta, kappa, agg):
    if agg == "threshold":
        return phc.diagnostics(w, s, cores, delta, kappa)
    r = ptp.token_scores(cores["h"], w).astype(np.float64) + s
    return {"active_mass_frac": 1.0, "top_quantile_hit_frac": float("nan"),
            "s_mean": float(s.mean()), "s_pos_frac": float((s > 0).mean()),
            "s_sat_frac": float((s > 0.99 * kappa).mean()),
            "d_mean": float(r.mean()), "r_mean": float(r.mean())}


def main(argv=None) -> int:
    args = parse_args(argv)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    cache = {}
    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        lim = args.limit_charts if s == "train" else args.limit_eval_charts
        cache[s] = phc.load_cores(Path(args.core_cache), s, lim)
        print("[cont] cache %s charts=%d cores=%d" %
              (s, len(cache[s]["chart_ids"]), len(cache[s]["p"])), flush=True)

    df = pd.read_parquet(args.split_table)
    tr = df[df.split == "train"].copy()
    tr = tr[tr.beatmap_id.isin(set(int(c) for c in cache["train"]["chart_ids"]))]
    pos_tr = {int(c): i for i, c in enumerate(cache["train"]["chart_ids"])}
    items = tr.beatmap_id.map(pos_tr).to_numpy(np.int64)
    loss_tr = tr.loss.to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    ia, ib, ysign, ylog, yacc, total = sample_pairs_cont(
        items, loss_tr, groups, args.fit_pairs, rng)
    if args.limit_pairs:
        ia, ib = ia[:args.limit_pairs], ib[:args.limit_pairs]
        ysign, ylog, yacc = ysign[:args.limit_pairs], ylog[:args.limit_pairs], yacc[:args.limit_pairs]
    print("[cont] fit pairs %d / %d" % (len(ysign), total), flush=True)
    print("[cont] ylog mean=%.4f sd=%.4f  yacc mean=%.4f sd=%.4f" %
          (ylog.mean(), ylog.std(), yacc.mean(), yacc.std()), flush=True)
    print("[cont] sign check ylog|y=1 mean=%.4f  ylog|y=0 mean=%.4f" %
          (ylog[ysign == 1].mean(), ylog[ysign == 0].mean()), flush=True)

    va = phc.pairs_for(df, "val", {int(c): i for i, c in enumerate(cache["val"]["chart_ids"])})
    te = phc.pairs_for(df, "test", {int(c): i for i, c in enumerate(cache["test"]["chart_ids"])})
    print("[cont] val pairs %d test pairs %d" % (len(va[2]), len(te[2])), flush=True)

    ctr = cache["train"]
    Xnw = phc.chart_mean(ctr["h"], ctr["p"], ctr["ptr"])
    w0, obj0 = ptp.fit_logistic(Xnw, np.zeros(len(Xnw)), ia, ib, ysign, args.lam)
    print("[cont] noteweight init obj=%.5f |w|=%.4f" %
          (obj0, np.linalg.norm(w0)), flush=True)

    results = {"args": vars(args), "init_obj": float(obj0),
               "init_w_norm": float(np.linalg.norm(w0)), "arms": {}}
    log_path = out_dir / "continuous_loss.json"
    arm_iter = open(out_dir / "iterations.jsonl", "a", encoding="utf-8")

    s_cache = {}

    def get_s(kind, split):
        key = (kind, split)
        if key not in s_cache:
            cores = ctr if split == "train" else cache[split]
            s_cache[key] = make_s(kind, cores, w0, args)
            print("[cont] computed s %s/%s" % (kind, split), flush=True)
        return s_cache[key]

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        cfg = ARM_CFG[arm]
        agg, loss, skind, target = cfg["agg"], cfg["loss"], cfg["s"], cfg["target"]
        yt = yacc if target == "acc" else ylog
        s_tr = get_s(skind, "train")
        s_va = get_s(skind, "val")
        s_te = get_s(skind, "test")
        sy = float(np.std(yt)) if loss != "bt" else 1.0
        beta_train = (target_beta(w0, ctr, s_tr, ia, ib, yt, agg, args.delta)
                      if loss != "bt" else 1.0)
        hd_eff = args.huber_delta
        print("[cont] arm %s: agg=%s loss=%s s=%s target=%s | s_mean=%.3f s_pos=%.3f beta_train=%.3f sy=%.4f hd=%.3f" %
              (arm, agg, loss, skind, target, s_tr.mean(), (s_tr > 0).mean(),
               beta_train, sy, hd_eff), flush=True)
        w, hist = fit_arm(w0, ctr, s_tr, ia, ib, ysign, yt, loss, args.lam,
                          args.delta, agg, args.max_outer, args.polish_steps,
                          hd_eff, beta_train, sy)
        np.save(out_dir / ("w_%s.npy" % arm), w.astype(np.float32))
        for h in hist:
            h["arm"] = arm
            arm_iter.write(json.dumps(h) + "\n")
        arm_iter.flush()
        rec = {"cfg": cfg, "w_norm": float(np.linalg.norm(w)), "hist": hist,
               "beta_train": float(beta_train), "sy": float(sy),
               "hd_eff": float(hd_eff)}
        x_val = chart_scores_arm(w, s_va, cache["val"], args.delta, agg)
        x_te = chart_scores_arm(w, s_te, cache["test"], args.delta, agg)
        beta, val_nll = ptp.fit_beta(x_val, va[0], va[1], va[2])
        te_nll = ptp.pair_nll(x_te, te[0], te[1], te[2], beta)
        rec.update({"beta": float(beta), "val_nll": float(val_nll),
                    "test_nll": float(te_nll)})
        rec["diag_train"] = diag_arm(w, s_tr, ctr, args.delta, args.kappa, agg)
        pd.DataFrame({"beatmap_id": cache["val"]["chart_ids"], "x": x_val}).to_parquet(
            out_dir / ("x_%s_%s_val.parquet" % (arm, agg)), index=False)
        pd.DataFrame({"beatmap_id": cache["test"]["chart_ids"], "x": x_te}).to_parquet(
            out_dir / ("x_%s_%s_test.parquet" % (arm, agg)), index=False)
        results["arms"][arm] = rec
        log_path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
        print("[cont]   val=%.6f test=%.6f beta=%.3f |w|=%.3f" %
              (val_nll, te_nll, beta, np.linalg.norm(w)), flush=True)
        print("[cont]   diag %s" % json.dumps(rec["diag_train"]), flush=True)

    arm_iter.close()
    results["elapsed_sec"] = round(time.time() - t_all, 1)
    log_path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print("[cont] done -> %s" % log_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
