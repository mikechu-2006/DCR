#!/usr/bin/env python3
"""probe_history_core -- E0/E1a/E2 on the 30-token core cache.

Arms (all share one local core cache and the same head-fitting budget):
  e0           s = 0
  e1a          rate form from a fixed load proxy built from raw note counts
  e1a_shuffle  same, but the load sequence is permuted inside each chart
  e2           gap form from the frozen noteweight snapshot d^(0)
  e2_shuffle   same, but d^(0) is permuted inside each chart

The local head is trained with the judgement-weighted mean aggregation (convex
logistic, one solve) and with the threshold aggregation (active-set loop with
the frozen s as an offset, true-loss acceptance, L-BFGS polish).

Example:
  python scripts/probe_history_core.py --core-cache data/processed/h4c_a20d_core_states \
    --split-table data/processed/step1_h4c_s1.parquet --fit-pairs 2000000 \
    --out-dir results/d2v_e1_e3/h4c/a20d/history_core/s1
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

import probe_threshold_pool as ptp  # noqa: E402

DIM = 512


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core-cache", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--arms", default="e0,e1a,e1a_shuffle,e2,e2_shuffle")
    ap.add_argument("--aggs", default="mean,threshold")
    ap.add_argument("--delta", type=float, default=0.035)
    ap.add_argument("--kappa", type=float, default=3.0)
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--taus", default="5,20,60")
    ap.add_argument("--f-rest", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--max-outer", type=int, default=6)
    ap.add_argument("--polish-steps", type=int, default=20)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def load_cores(root: Path, split: str, limit: int = 0):
    d = root / split
    idx = pd.read_parquet(d / "index.parquet")
    h = np.memmap(d / "h.bin", dtype=np.float16, mode="r").reshape(-1, DIM)
    bid = idx.beatmap_id.to_numpy(np.int64)
    change = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1]])
    chart_ids = bid[change].astype(np.int64)
    ptr = np.r_[change, len(bid)].astype(np.int64)
    n = idx.n.to_numpy(np.float32)
    t = idx.t_ms.to_numpy(np.float64)
    nobj = idx.n_obj.to_numpy(np.float32)
    hold = idx.hold_frac.to_numpy(np.float32)
    if limit and len(chart_ids) > limit:
        chart_ids = chart_ids[:limit]
        ptr = ptr[: limit + 1].copy()
        m = int(ptr[-1])
        h = h[:m]
        n, t, nobj, hold = n[:m], t[:m], nobj[:m], hold[:m]
    return {"split": split, "h": h, "p": n, "t": t, "nobj": nobj, "hold": hold,
            "chart_ids": chart_ids, "ptr": ptr}


def chart_mean(h, p, ptr):
    C = len(ptr) - 1
    X = np.zeros((C, DIM), np.float32)
    for c in range(C):
        a, b = int(ptr[c]), int(ptr[c + 1])
        P = float(p[a:b].sum())
        if P > 0:
            X[c] = h[a:b].astype(np.float32).T @ p[a:b] / P
    return X


def s_e1a(cores, kappa, taus, shuffle_rng=None):
    p, t = cores["p"], cores["t"]
    u = np.clip(0.7 * np.minimum(cores["nobj"] / 0.6 / 16.0, 1.0)
                + 0.3 * cores["hold"], 0.0, 1.0)
    s = np.zeros(len(p), np.float64)
    taus = np.asarray(taus, np.float64)
    rho_core = np.exp(-0.6 / taus)
    for c in range(len(cores["ptr"]) - 1):
        a, b = int(cores["ptr"][c]), int(cores["ptr"][c + 1])
        S = np.zeros(len(taus))
        if shuffle_rng is not None and b - a > 1:
            uu = u[a:b][shuffle_rng.permutation(b - a)]
        else:
            uu = u[a:b]
        prev = t[a]
        for i in range(a, b):
            gap = (t[i] - prev) / 1000.0 - 0.6
            if gap > 0:
                S = S * np.exp(-gap / taus)
            s[i] = kappa * float(S.mean())
            S = rho_core * S + (1.0 - rho_core) * uu[i - a]
            prev = t[i]
    return s


def s_e2(cores, d0, kappa, tau, f_rest, shuffle_rng=None):
    p, t = cores["p"], cores["t"]
    s = np.zeros(len(p), np.float64)
    rho_core = float(np.exp(-0.6 / tau))
    for c in range(len(cores["ptr"]) - 1):
        a, b = int(cores["ptr"][c]), int(cores["ptr"][c + 1])
        dd = d0[a:b]
        if shuffle_rng is not None and b - a > 1:
            dd = dd[shuffle_rng.permutation(b - a)]
        F = float(f_rest)
        prev = t[a]
        for i in range(a, b):
            gap = (t[i] - prev) / 1000.0 - 0.6
            if gap > 0:
                r = float(np.exp(-gap / tau))
                F = r * F + (1.0 - r) * f_rest
            s[i] = float(np.clip(F - d0[i], 0.0, kappa))
            F = rho_core * F + (1.0 - rho_core) * (dd[i - a] + kappa)
            prev = t[i]
    return s


def active_features_s(h, p, ptr, acts, delta, s):
    C = len(ptr) - 1
    X = np.zeros((C, DIM), np.float32)
    off = np.zeros(C, np.float64)
    for c in range(C):
        a, b = int(ptr[c]), int(ptr[c + 1])
        pa = p[a:b] * acts[c]
        PA = float(pa.sum())
        if PA > 0:
            X[c] = h[a:b].astype(np.float32).T @ pa / PA
            off[c] = (float((s[a:b] * pa).sum()) - delta * float(p[a:b].sum())) / PA
    return X, off


def exact_eval(w, h, p, ptr, s, ia, ib, y, lam, delta, need_grad=False):
    d = ptp.token_scores(h, w).astype(np.float64) + s
    x, acts = ptp.chart_scores(d, p, ptr, delta)
    u = x[ib] - x[ia]
    nll = np.logaddexp(0.0, u) - y * u
    val = float(nll.mean() + lam * float(w @ w))
    if not need_grad:
        return val, None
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
    return val, grad


def fit_arm(w0, cores, s, ia, ib, y, lam, delta, max_outer, polish):
    h, p, ptr = cores["h"], cores["p"], cores["ptr"]
    w = w0.copy()
    hist = []
    for it in range(max_outer):
        r = ptp.token_scores(h, w).astype(np.float64) + s
        x, acts = ptp.chart_scores(r, p, ptr, delta)
        X, off = active_features_s(h, p, ptr, acts, delta, s)
        w_new, _ = ptp.fit_logistic(X, off, ia, ib, y, lam)
        l_old, _ = exact_eval(w, h, p, ptr, s, ia, ib, y, lam, delta)
        l_new, _ = exact_eval(w_new, h, p, ptr, s, ia, ib, y, lam, delta)
        if l_new <= l_old:
            w = w_new
        else:
            w_half = 0.5 * w + 0.5 * w_new
            l_half, _ = exact_eval(w_half, h, p, ptr, s, ia, ib, y, lam, delta)
            if l_half < l_old:
                w = w_half
            else:
                hist.append({"outer": it, "loss": l_old, "stop": "no_descent"})
                break
        x2, acts2 = ptp.chart_scores(ptp.token_scores(h, w).astype(np.float64) + s,
                                     p, ptr, delta)
        changed = sum(int((acts[c] != acts2[c]).sum()) for c in range(len(acts)))
        hist.append({"outer": it, "loss": float(l_new), "changed": int(changed)})
        if changed == 0:
            break
    if polish > 0:
        r = minimize(lambda ww: exact_eval(ww, h, p, ptr, s, ia, ib, y, lam, delta,
                                           need_grad=True),
                     w, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=polish, gtol=1e-7, ftol=1e-12))
        w = r.x
        hist.append({"polish": float(r.fun), "nit": int(r.nit)})
    return w, hist


def fit_arm_e3(w0, cores, ia, ib, y, lam, delta, kappa, tau, f_rest,
               max_outer, polish):
    """E3: gap form with s refreshed from the current d at every outer round.

    Each outer round freezes s and the active set, solves the convex subproblem,
    then refreshes s at the candidate w and accepts only if the true NLL drops;
    otherwise it backtracks along w_k -> w_{k+1}, refreshing s at every trial.
    If no trial improves, the freeze-refresh fixed point is reported.
    """
    h, p, ptr = cores["h"], cores["p"], cores["ptr"]
    w = w0.copy()
    d = ptp.token_scores(h, w).astype(np.float64)
    s = s_e2(cores, d, kappa, tau, f_rest)
    l_old, _ = exact_eval(w, h, p, ptr, s, ia, ib, y, lam, delta)
    hist = []
    for it in range(max_outer):
        x, acts = ptp.chart_scores(d + s, p, ptr, delta)
        X, off = active_features_s(h, p, ptr, acts, delta, s)
        w_new, _ = ptp.fit_logistic(X, off, ia, ib, y, lam)
        d_new = ptp.token_scores(h, w_new).astype(np.float64)
        s_new = s_e2(cores, d_new, kappa, tau, f_rest)
        l_new, _ = exact_eval(w_new, h, p, ptr, s_new, ia, ib, y, lam, delta)
        if l_new <= l_old:
            w, d, s, l_old = w_new, d_new, s_new, l_new
            how = "full"
        else:
            best = None
            for step in (0.5, 0.25, 0.125):
                wt = w + step * (w_new - w)
                dt = ptp.token_scores(h, wt).astype(np.float64)
                st = s_e2(cores, dt, kappa, tau, f_rest)
                lt, _ = exact_eval(wt, h, p, ptr, st, ia, ib, y, lam, delta)
                if lt < l_old and (best is None or lt < best[3]):
                    best = (wt, dt, st, lt)
            if best is None:
                hist.append({"outer": it, "loss": float(l_old), "stop": "no_descent"})
                break
            w, d, s, l_old = best
            how = "backtrack"
        x2, acts2 = ptp.chart_scores(d + s, p, ptr, delta)
        changed = sum(int((acts[c] != acts2[c]).sum()) for c in range(len(acts)))
        hist.append({"outer": it, "loss": float(l_old), "changed": int(changed),
                     "accept": how})
        if changed == 0 and how == "full":
            break
    if polish > 0:
        r = minimize(lambda ww: exact_eval(ww, h, p, ptr, s, ia, ib, y, lam, delta,
                                           need_grad=True),
                     w, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=polish, gtol=1e-7, ftol=1e-12))
        w = r.x
        d2 = ptp.token_scores(h, w).astype(np.float64)
        s2 = s_e2(cores, d2, kappa, tau, f_rest)
        l2, _ = exact_eval(w, h, p, ptr, s2, ia, ib, y, lam, delta)
        hist.append({"polish": float(r.fun), "nit": int(r.nit),
                     "true_after_refresh": float(l2)})
        s = s2
    return w, s, hist


def score_arm(w, s, cores, delta, agg):
    r = ptp.token_scores(cores["h"], w).astype(np.float64) + s
    p, ptr = cores["p"], cores["ptr"]
    if agg == "mean":
        num = np.add.reduceat(p * r, ptr[:-1])
        den = np.add.reduceat(p, ptr[:-1])
        return num / np.maximum(den, 1e-12)
    x, _ = ptp.chart_scores(r, p, ptr, delta)
    return x


def diagnostics(w, s, cores, delta, kappa):
    r = ptp.token_scores(cores["h"], w).astype(np.float64) + s
    x, acts = ptp.chart_scores(r, cores["p"], cores["ptr"], delta)
    p = cores["p"]
    act_mass = 0.0
    hit_mass = 0.0
    for c, ac in enumerate(acts):
        a, b = int(cores["ptr"][c]), int(cores["ptr"][c + 1])
        pa = p[a:b] * ac
        act_mass += float(pa.sum())
        hit_mass += float((pa * (s[a:b] > 0)).sum())
    return {"active_mass_frac": float(act_mass / max(1e-12, p.sum())),
            "top_quantile_hit_frac": float(hit_mass / max(1e-12, act_mass)),
            "s_mean": float(s.mean()),
            "s_pos_frac": float((s > 0).mean()),
            "s_sat_frac": float((s > 0.99 * kappa).mean())}


def pairs_for(df, split, pos):
    tab = df[df.split == split]
    tab = tab[tab.beatmap_id.isin(set(pos))]
    return ptp.build_pairs(tab, pos)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cache = {}
    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        lim = args.limit_charts if s == "train" else 0
        cache[s] = load_cores(Path(args.core_cache), s, lim)
        print("[hist] cache %s charts=%d cores=%d" %
              (s, len(cache[s]["chart_ids"]), len(cache[s]["p"])), flush=True)
    df = pd.read_parquet(args.split_table)
    tr = df[df.split == "train"].copy()
    tr = tr[tr.beatmap_id.isin(set(int(c) for c in cache["train"]["chart_ids"]))]
    pos_tr = {int(c): i for i, c in enumerate(cache["train"]["chart_ids"])}
    items = tr.beatmap_id.map(pos_tr).to_numpy(np.int64)
    loss_tr = tr.loss.to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    cap = args.fit_pairs
    ia, ib, y, total = ptp.sample_pairs(items, loss_tr, groups, cap, rng)
    print("[hist] fit pairs %d / %d" % (len(y), total), flush=True)
    va = pairs_for(df, "val", {int(c): i for i, c in enumerate(cache["val"]["chart_ids"])})
    te = pairs_for(df, "test", {int(c): i for i, c in enumerate(cache["test"]["chart_ids"])})
    print("[hist] val pairs %d test pairs %d" % (len(va[2]), len(te[2])), flush=True)

    ctr = cache["train"]
    Xnw = chart_mean(ctr["h"], ctr["p"], ctr["ptr"])
    w0, obj0 = ptp.fit_logistic(Xnw, np.zeros(len(Xnw)), ia, ib, y, args.lam)
    print("[hist] noteweight init obj=%.5f |w|=%.4f" % (obj0, np.linalg.norm(w0)),
          flush=True)
    taus = [float(x) for x in args.taus.split(",")]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    aggs = [a.strip() for a in args.aggs.split(",") if a.strip()]

    def make_s(arm_name, cores, rng_):
        if arm_name == "e0":
            return np.zeros(len(cores["p"]))
        if arm_name in ("e1a", "e1a_shuffle"):
            return s_e1a(cores, args.kappa, taus,
                         rng_ if arm_name.endswith("shuffle") else None)
        d0 = ptp.token_scores(cores["h"], w0).astype(np.float64)
        if arm_name in ("e2", "e2_shuffle"):
            return s_e2(cores, d0, args.kappa, args.tau, args.f_rest,
                        rng_ if arm_name.endswith("shuffle") else None)
        raise SystemExit("unknown arm %s" % arm_name)

    arm_desc = {
        "e0": "s = 0",
        "e1a": "rate from raw load proxy, fixed tau 5/20/60, fixed equal lambda",
        "e1a_shuffle": "e1a with the load sequence permuted inside each chart",
        "e2": "gap from frozen noteweight snapshot d0, F_rest=%.3g" % args.f_rest,
        "e2_shuffle": "e2 with d0 permuted inside each chart",
        "e3": "gap from the current d, refreshed at every outer round",
    }

    results = {"args": vars(args), "init_obj": float(obj0),
               "init_w_norm": float(np.linalg.norm(w0)), "arms": {}}
    arm_iter = open(out_dir / "iterations.jsonl", "a", encoding="utf-8")

    for arm in arms:
        str_ = arm_desc[arm]
        rng_tr = np.random.default_rng(args.seed + 17)
        if arm == "e3":
            w, s, hist = fit_arm_e3(w0, ctr, ia, ib, y, args.lam, args.delta,
                                    args.kappa, args.tau, args.f_rest,
                                    args.max_outer, args.polish_steps)
        else:
            s = make_s(arm, ctr, rng_tr)
            w, hist = fit_arm(w0, ctr, s, ia, ib, y, args.lam, args.delta,
                              args.max_outer, args.polish_steps)
        print("[hist] arm %s: %s | s_mean=%.3f s_pos=%.3f sat=%.3f" %
              (arm, str_, s.mean(), (s > 0).mean(),
               (s > 0.99 * args.kappa).mean()), flush=True)
        np.save(out_dir / ("w_%s.npy" % arm), w.astype(np.float32))
        for h in hist:
            h["arm"] = arm
            arm_iter.write(json.dumps(h) + "\n")
        arm_iter.flush()
        rec = {"desc": str_, "w_norm": float(np.linalg.norm(w)), "hist": hist}
        s_eval = {}
        if arm == "e3":
            for split in ("val", "test"):
                dsp = ptp.token_scores(cache[split]["h"], w).astype(np.float64)
                s_eval[split] = s_e2(cache[split], dsp, args.kappa, args.tau,
                                     args.f_rest)
        else:
            for k, split in enumerate(("val", "test")):
                s_eval[split] = make_s(arm, cache[split],
                                       np.random.default_rng(args.seed + 1000 + k))
        for agg in aggs:
            x_val = score_arm(w, s_eval["val"], cache["val"], args.delta, agg)
            x_te = score_arm(w, s_eval["test"], cache["test"], args.delta, agg)
            beta, val_nll = ptp.fit_beta(x_val, va[0], va[1], va[2])
            te_nll = ptp.pair_nll(x_te, te[0], te[1], te[2], beta)
            rec[agg] = {"beta": float(beta), "val_nll": float(val_nll),
                        "test_nll": float(te_nll)}
            pd.DataFrame({"beatmap_id": cache["val"]["chart_ids"], "x": x_val}).to_parquet(
                out_dir / ("x_%s_%s_val.parquet" % (arm, agg)), index=False)
            pd.DataFrame({"beatmap_id": cache["test"]["chart_ids"], "x": x_te}).to_parquet(
                out_dir / ("x_%s_%s_test.parquet" % (arm, agg)), index=False)
            print("[hist]   %-9s val=%.6f test=%.6f beta=%.3f" %
                  (agg, val_nll, te_nll, beta), flush=True)
        rec["diag_train"] = diagnostics(w, s, ctr, args.delta, args.kappa)
        results["arms"][arm] = rec
        print("[hist]   diag %s" % json.dumps(rec["diag_train"]), flush=True)
        (out_dir / "history_core.json").write_text(
            json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    arm_iter.close()
    results["elapsed_sec"] = round(time.time() - t_all, 1)
    (out_dir / "history_core.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print("[hist] done -> %s" % (out_dir / "history_core.json"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
