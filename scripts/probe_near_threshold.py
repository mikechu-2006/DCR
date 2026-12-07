#!/usr/bin/env python3
"""probe_near_threshold -- E0/E2 baselines plus near-threshold candidate arms.

The hard threshold forward and the fixed-active-set convex logistic are kept.
A fixed per-outer candidate set N_k of segments just below the threshold gets
a convex near-threshold penalty (squared or linear), so segments that were
prematurely pushed below x still receive a gradient.  The final chart score is
still the hard threshold; the penalty is training-only.

Arms:
  e0              s=0, hard threshold, no near term
  e2              E2 hand-written s, hard threshold, no near term
  near_sq         E2 s + squared near-threshold penalty
  near_lin        E2 s + linear near-threshold penalty
  near_sq_rand    E2 s + squared penalty on a random candidate set (placebo)
  near_sq_shuf    E2 s + squared penalty with shuffled candidate weights

Example (HPC smoke):
  python scripts/probe_near_threshold.py     --core-cache data/processed/h4c_a20d_core_states     --split-table data/processed/step1_h4c_s1.parquet     --arms e0,e2,near_sq --fit-pairs 100000 --max-outer 3     --limit-charts 100 --near-margin 0.1 --near-lambda 0.01     --out-dir results/d2v_e1_e3/h4c/a20d/near_threshold/smoke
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core-cache", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--arms", default="e0,e2,near_sq,near_lin")
    ap.add_argument("--aggs", default="mean,threshold")
    ap.add_argument("--delta", type=float, default=0.035)
    ap.add_argument("--kappa", type=float, default=3.0)
    ap.add_argument("--s-tau", dest="s_tau", type=float, default=10.0)
    ap.add_argument("--f-rest", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--max-outer", type=int, default=6)
    ap.add_argument("--polish-steps", type=int, default=20)
    ap.add_argument("--limit-charts", type=int, default=0,
                    help="limit train charts (smoke)")
    ap.add_argument("--limit-eval-charts", type=int, default=0,
                    help="limit val/test charts (smoke)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--asym-a", type=float, default=1.0,
                    help=">1: up-updates use a*delta and the modified features are damped by 1/a")
    ap.add_argument("--anneal", choices=["none", "linear", "exp"], default="none")
    ap.add_argument("--delta-start", type=float, default=0.0,
                    help="anneal start delta (0 -> use --delta)")
    ap.add_argument("--delta-end", type=float, default=0.0,
                    help="anneal end delta (0 -> use --delta)")
    ap.add_argument("--init", choices=["w0", "e2", "random"], default="w0")
    ap.add_argument("--init-w", default="")
    ap.add_argument("--near-margin", type=float, default=0.1)
    ap.add_argument("--near-quantile", type=float, default=0.0,
                    help="if >0, candidate set is the top-q judgment mass below x")
    ap.add_argument("--near-lambda", type=float, default=1e-2)
    ap.add_argument("--near-mode", choices=["sq", "lin", "none"], default="sq")
    ap.add_argument("--near-weight", choices=["one", "sigmoid"], default="one")
    ap.add_argument("--near-tau", type=float, default=0.05)
    ap.add_argument("--near-candidate", choices=["margin", "quantile", "random"],
                    default="margin")
    ap.add_argument("--near-random-frac", type=float, default=0.1)
    ap.add_argument("--near-random-match-margin", action="store_true",
                    help="random placebo uses the same per-chart count as the margin set")
    ap.add_argument("--near-shuffle-weights", action="store_true")
    ap.add_argument("--near-max-candidates", type=int, default=1_000_000)
    ap.add_argument("--save-audit", action="store_true")
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


# ------------------------------------------------------------------ candidate
def _candidate_indices(rc, pc, xc, mode, margin, quantile, frac, rng,
                       match_margin=False):
    below = rc <= xc
    if not bool(below.any()):
        return np.zeros(0, dtype=np.int64)
    if mode == "random":
        nb = int(below.sum())
        if match_margin:
            n = int(np.count_nonzero(below & (rc > xc - float(margin))))
        else:
            n = int(round(frac * nb))
        n = max(1, min(n, nb))
        return np.flatnonzero(below)[rng.choice(nb, size=n, replace=False)]
    if mode == "quantile":
        ii = np.flatnonzero(below)
        order = ii[np.argsort(-rc[ii], kind="stable")]
        target = float(quantile) * float(pc[below].sum())
        if target <= 0:
            return order[:1]
        cum = np.cumsum(pc[order])
        k = int(np.searchsorted(cum, target, side="left")) + 1
        return order[:max(1, min(k, len(order)))]
    # margin
    return np.flatnonzero(below & (rc > xc - float(margin)))


def build_candidates(r, p, ptr, x, args, rng):
    """Return (idx, xN, qN) over all charts; idx are flat token indices."""
    idxs, xs, qs = [], [], []
    for c in range(len(ptr) - 1):
        a, b = int(ptr[c]), int(ptr[c + 1])
        if b <= a:
            continue
        ii = _candidate_indices(r[a:b], p[a:b], x[c], args.near_candidate,
                                args.near_margin, args.near_quantile,
                                args.near_random_frac, rng,
                                args.near_random_match_margin)
        if len(ii) == 0:
            continue
        ii = ii + a
        idxs.append(ii.astype(np.int64))
        xs.append(np.full(len(ii), x[c], dtype=np.float64))
        if args.near_weight == "sigmoid":
            qs.append(expit((r[ii] - x[c]) / max(args.near_tau, 1e-9)))
        else:
            qs.append(np.ones(len(ii), dtype=np.float64))
    if not idxs:
        return (np.zeros(0, np.int64), np.zeros(0, np.float64),
                np.zeros(0, np.float64))
    idx = np.concatenate(idxs)
    xN = np.concatenate(xs)
    qN = np.concatenate(qs)
    if args.near_shuffle_weights and len(qN) > 1:
        qN = qN[rng.permutation(len(qN))]
    if len(idx) > args.near_max_candidates:
        keep = rng.choice(len(idx), size=args.near_max_candidates, replace=False)
        idx, xN, qN = idx[keep], xN[keep], qN[keep]
    return idx, xN, qN


# --------------------------------------------------------------------- fitting
def fit_logistic_near(X, b, ia, ib, y, lam, hN, sN, xN, qN,
                      near_mode="sq", near_lambda=1e-2, maxiter=300):
    """Convex logistic + L2 + fixed near-threshold penalty.

    hN: (Nc, 512) candidate token features
    sN: (Nc,) fixed history term
    xN: (Nc,) chart threshold at the current outer iteration
    qN: (Nc,) candidate weights (fixed)
    """
    M = X.shape[0]
    D = X.shape[1]
    N = float(max(1, len(y)))
    Nc = int(len(qN))
    use_near = near_mode in ("sq", "lin") and Nc > 0

    def f(w):
        z = X @ w + b
        u = z[ib] - z[ia]
        nll = np.logaddexp(0.0, u) - y * u
        du = (expit(u) - y) / N
        g = (np.bincount(ib, weights=du, minlength=M)
             - np.bincount(ia, weights=du, minlength=M))
        obj = float(nll.mean() + lam * float(w @ w))
        grad = X.T @ g + 2.0 * lam * w
        if use_near:
            dN = hN @ w
            resid = dN + sN - xN
            if near_mode == "sq":
                obj += float(near_lambda * np.mean(qN * resid * resid))
                grad = grad + (2.0 * near_lambda / Nc) * (hN.T @ (qN * resid))
            else:
                obj += float(near_lambda * np.mean(qN * resid))
                grad = grad + (near_lambda / Nc) * (hN.T @ qN)
        return obj, grad

    r = minimize(f, np.zeros(D, np.float64), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    return r.x, float(r.fun)


def delta_at(args, it):
    if args.anneal == "none":
        return float(args.delta)
    start = float(args.delta_start) if args.delta_start > 0 else float(args.delta)
    end = float(args.delta_end) if args.delta_end > 0 else float(args.delta)
    t = 0.0 if args.max_outer <= 1 else float(it) / float(args.max_outer - 1)
    if args.anneal == "linear":
        return start + (end - start) * t
    if args.anneal == "exp":
        return start * (end / max(start, 1e-12)) ** t
    return float(args.delta)


def active_features_asym(h, p, ptr, acts_dn, acts_up, delta_dn, delta_up,
                         s, asym_a, g_chart):
    """Standard active features, blended toward the larger-delta active set
    for charts whose chart-level gradient is positive (being pushed up).

    The blend is X + (X_up - X)/a, i.e. the *modification* from the larger
    delta is damped by 1/a.  The subproblem stays convex because both X and
    X_up are fixed for the current outer iteration.
    """
    X_dn, off_dn = phc.active_features_s(h, p, ptr, acts_dn, delta_dn, s)
    if asym_a <= 1.0:
        return X_dn, off_dn, np.zeros(len(ptr) - 1, dtype=bool)
    X_up, off_up = phc.active_features_s(h, p, ptr, acts_up, delta_up, s)
    n_up = np.array([int(a.sum()) for a in acts_up], dtype=np.int64)
    up = (np.asarray(g_chart) > 0) & (n_up > 0)
    X = X_dn.copy()
    off = off_dn.copy()
    if bool(up.any()):
        X[up] = X_dn[up] + (X_up[up] - X_dn[up]) / float(asym_a)
        off[up] = off_dn[up] + (off_up[up] - off_dn[up]) / float(asym_a)
    return X, off, up


def fit_arm_near(w0, cores, s, ia, ib, y, args):
    h, p, ptr = cores["h"], cores["p"], cores["ptr"]
    w = w0.copy()
    d = ptp.token_scores(h, w).astype(np.float64)
    l_old, _ = phc.exact_eval(w, h, p, ptr, s, ia, ib, y, args.lam,
                               delta_at(args, 0))
    hist = []
    rng = np.random.default_rng(args.seed + 9001)
    for it in range(args.max_outer):
        dk = delta_at(args, it)
        r = d + s
        x, acts = ptp.chart_scores(r, p, ptr, dk)
        n_asym_up = 0
        if args.asym_a > 1.0:
            x_up, acts_up = ptp.chart_scores(r, p, ptr, args.asym_a * dk)
            gp = expit(x[ib] - x[ia]) - y
            n_chart = len(ptr) - 1
            g_chart = (np.bincount(ib, weights=gp, minlength=n_chart)
                       - np.bincount(ia, weights=gp, minlength=n_chart))
            X, off, up = active_features_asym(
                h, p, ptr, acts, acts_up, dk, args.asym_a * dk, s,
                args.asym_a, g_chart)
            n_asym_up = int(up.sum())
        else:
            X, off = phc.active_features_s(h, p, ptr, acts, dk, s)
        if args.near_mode != "none":
            idx, xN, qN = build_candidates(r, p, ptr, x, args, rng)
        else:
            idx = np.zeros(0, np.int64)
            xN = np.zeros(0, np.float64)
            qN = np.zeros(0, np.float64)
        if len(idx):
            hN = np.asarray(h[idx], dtype=np.float32)
            sN = s[idx]
        else:
            hN = np.zeros((0, h.shape[1]), np.float32)
            sN = np.zeros(0, np.float64)
        w_new, obj_new = fit_logistic_near(
            X, off, ia, ib, y, args.lam, hN, sN, xN, qN,
            near_mode=args.near_mode, near_lambda=args.near_lambda)
        d_new = ptp.token_scores(h, w_new).astype(np.float64)
        l_new, _ = phc.exact_eval(w_new, h, p, ptr, s, ia, ib, y,
                                  args.lam, dk)
        if l_new <= l_old:
            w, d, l_old = w_new, d_new, l_new
            how = "full"
        else:
            best = None
            for step in (0.5, 0.25, 0.125):
                wt = w + step * (w_new - w)
                dt = ptp.token_scores(h, wt).astype(np.float64)
                lt, _ = phc.exact_eval(wt, h, p, ptr, s, ia, ib, y,
                                       args.lam, dk)
                if lt < l_old and (best is None or lt < best[2]):
                    best = (wt, dt, lt)
            if best is None:
                hist.append({"outer": it, "loss": float(l_old),
                             "stop": "no_descent", "n_cand": int(len(idx)),
                             "n_act": int(sum(int(a.sum()) for a in acts)),
                             "delta": float(dk), "asym_up": n_asym_up})
                break
            w, d, l_old = best
            how = "backtrack"
        x2, acts2 = ptp.chart_scores(d + s, p, ptr, dk)
        changed = sum(int((acts[c] != acts2[c]).sum()) for c in range(len(acts)))
        hist.append({"outer": it, "loss": float(l_old),
                     "changed": int(changed), "accept": how,
                     "n_cand": int(len(idx)),
                     "n_act": int(sum(int(a.sum()) for a in acts)),
                     "delta": float(dk), "asym_up": n_asym_up,
                     "sub_obj": float(obj_new)})
    if args.polish_steps > 0:
        # Hard-objective polish, same as E2: protects chart NLL.
        r = minimize(lambda ww: phc.exact_eval(ww, h, p, ptr, s, ia, ib, y,
                                               args.lam, args.delta, need_grad=True),
                     w, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=args.polish_steps, gtol=1e-7, ftol=1e-12))
        w = r.x
        hist.append({"polish": float(r.fun), "nit": int(r.nit)})
    return w, hist


# ----------------------------------------------------------------------- audit
def pack_acts(acts):
    return np.concatenate([a.astype(bool) for a in acts]) if acts else np.zeros(0, bool)


def save_audit(path, cores, s, w, delta):
    h, p, ptr = cores["h"], cores["p"], cores["ptr"]
    d = ptp.token_scores(h, w).astype(np.float64)
    r = d + s
    x, acts = ptp.chart_scores(r, p, ptr, delta)
    np.savez_compressed(
        path,
        chart_ids=np.asarray(cores["chart_ids"], np.int64),
        ptr=np.asarray(ptr, np.int64),
        p=np.asarray(p, np.float32),
        s=np.asarray(s, np.float32),
        r=np.asarray(r, np.float32),
        x=np.asarray(x, np.float32),
        acts=pack_acts(acts),
    )


# ------------------------------------------------------------------------ main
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
        print("[near] cache %s charts=%d cores=%d" %
              (s, len(cache[s]["chart_ids"]), len(cache[s]["p"])), flush=True)
    df = pd.read_parquet(args.split_table)
    tr = df[df.split == "train"].copy()
    tr = tr[tr.beatmap_id.isin(set(int(c) for c in cache["train"]["chart_ids"]))]
    pos_tr = {int(c): i for i, c in enumerate(cache["train"]["chart_ids"])}
    items = tr.beatmap_id.map(pos_tr).to_numpy(np.int64)
    loss_tr = tr.loss.to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    ia, ib, y, total = ptp.sample_pairs(items, loss_tr, groups, args.fit_pairs, rng)
    print("[near] fit pairs %d / %d" % (len(y), total), flush=True)
    va = phc.pairs_for(df, "val", {int(c): i for i, c in enumerate(cache["val"]["chart_ids"])})
    te = phc.pairs_for(df, "test", {int(c): i for i, c in enumerate(cache["test"]["chart_ids"])})
    print("[near] val pairs %d test pairs %d" % (len(va[2]), len(te[2])), flush=True)

    ctr = cache["train"]
    Xnw = phc.chart_mean(ctr["h"], ctr["p"], ctr["ptr"])
    w0, obj0 = ptp.fit_logistic(Xnw, np.zeros(len(Xnw)), ia, ib, y, args.lam)
    print("[near] noteweight init obj=%.5f |w|=%.4f" %
          (obj0, np.linalg.norm(w0)), flush=True)

    # E2 s is always built from the noteweight snapshot w0, not from the arm init.
    s = {}
    for split in ("train", "val", "test"):
        d0 = ptp.token_scores(cache[split]["h"], w0).astype(np.float64)
        s[split] = phc.s_e2(cache[split], d0, args.kappa, args.s_tau, args.f_rest)
    s0_train = np.zeros(len(ctr["p"]), np.float64)

    if args.init == "w0":
        w_init = w0
    elif args.init == "e2":
        path = Path(args.init_w or "results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/w_e2.npy")
        w_init = np.load(path).astype(np.float64)
    else:
        w_init = np.random.default_rng(args.seed + 3).normal(0, 0.01, len(w0))

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    aggs = [a.strip() for a in args.aggs.split(",") if a.strip()]
    arm_desc = {
        "e0": "s=0, hard threshold, no near term",
        "e2": "E2 s, hard threshold, no near term",
        "near_sq": "E2 s + squared near-threshold penalty",
        "near_lin": "E2 s + linear near-threshold penalty",
        "near_sq_rand": "E2 s + squared penalty on random candidates (placebo)",
        "near_sq_shuf": "E2 s + squared penalty with shuffled candidate weights",
        "asym_a2": "E2 s + asymmetric delta a=2 for up-updates (features damped 1/a)",
        "asym_a2_near": "E2 s + asym a=2 + squared near-threshold penalty",
        "asym_a3": "E2 s + asymmetric delta a=3 for up-updates (features damped 1/a)",
        "asym_a3_near": "E2 s + asym a=3 + squared near-threshold penalty",
        "asym_a4": "E2 s + asymmetric delta a=4 for up-updates (features damped 1/a)",
        "anneal": "E2 s + linear delta anneal 0.10 -> 0.035",
        "anneal_near": "E2 s + linear anneal 0.10 -> 0.035 + squared near penalty",
        "anneal_exp": "E2 s + exp delta anneal 0.10 -> 0.035",
    }
    arm_overrides = {
        "e0": {},
        "e2": {},
        "near_sq": {"near_mode": "sq"},
        "near_lin": {"near_mode": "lin"},
        "near_sq_rand": {"near_mode": "sq", "near_candidate": "random"},
        "near_sq_shuf": {"near_mode": "sq", "near_weight": "sigmoid",
                         "near_shuffle_weights": True},
        "asym_a2": {"asym_a": 2.0},
        "asym_a2_near": {"asym_a": 2.0, "near_mode": "sq"},
        "asym_a3": {"asym_a": 3.0},
        "asym_a3_near": {"asym_a": 3.0, "near_mode": "sq"},
        "asym_a4": {"asym_a": 4.0},
        "anneal": {"anneal": "linear", "delta_start": 0.10, "delta_end": 0.035},
        "anneal_near": {"anneal": "linear", "delta_start": 0.10,
                        "delta_end": 0.035, "near_mode": "sq"},
        "anneal_exp": {"anneal": "exp", "delta_start": 0.10, "delta_end": 0.035},
    }
    results = {"args": dict(vars(args)), "init_obj": float(obj0),
               "init_w_norm": float(np.linalg.norm(w_init)), "arms": {}}
    it_path = out_dir / "iterations.jsonl"
    it_f = open(it_path, "a", encoding="utf-8")

    for arm in arms:
        if arm not in arm_desc:
            raise SystemExit("unknown arm %s" % arm)
        s_train = s0_train if arm == "e0" else s["train"]
        s_val = np.zeros(len(cache["val"]["p"])) if arm == "e0" else s["val"]
        s_test = np.zeros(len(cache["test"]["p"])) if arm == "e0" else s["test"]
        # Reset per-arm options, then apply this arm's overrides.
        args.asym_a = 1.0
        args.anneal = "none"
        args.delta_start = 0.0
        args.delta_end = 0.0
        args.near_mode = "none"
        args.near_candidate = "margin"
        args.near_weight = "one"
        args.near_shuffle_weights = False
        args.near_random_match_margin = (arm == "near_sq_rand")
        for k, v in arm_overrides[arm].items():
            setattr(args, k, v)

        print("[near] arm %s: %s | s_mean=%.3f pos=%.3f sat=%.3f" %
              (arm, arm_desc[arm], s_train.mean(), (s_train > 0).mean(),
               (s_train > 0.99 * args.kappa).mean()), flush=True)
        w, hist = fit_arm_near(w_init, ctr, s_train, ia, ib, y, args)
        np.save(out_dir / ("w_%s.npy" % arm), w.astype(np.float32))
        for h in hist:
            h["arm"] = arm
            it_f.write(json.dumps(h) + "\n")
        it_f.flush()
        rec = {"desc": arm_desc[arm], "w_norm": float(np.linalg.norm(w)),
               "hist": hist}
        for agg in aggs:
            x_val = phc.score_arm(w, s_val, cache["val"], args.delta, agg)
            x_te = phc.score_arm(w, s_test, cache["test"], args.delta, agg)
            beta, val_nll = ptp.fit_beta(x_val, va[0], va[1], va[2])
            te_nll = ptp.pair_nll(x_te, te[0], te[1], te[2], beta)
            rec[agg] = {"beta": float(beta), "val_nll": float(val_nll),
                        "test_nll": float(te_nll)}
            pd.DataFrame({"beatmap_id": cache["val"]["chart_ids"], "x": x_val}).to_parquet(
                out_dir / ("x_%s_%s_val.parquet" % (arm, agg)), index=False)
            pd.DataFrame({"beatmap_id": cache["test"]["chart_ids"], "x": x_te}).to_parquet(
                out_dir / ("x_%s_%s_test.parquet" % (arm, agg)), index=False)
            print("[near]   %-9s val=%.6f test=%.6f beta=%.3f" %
                  (agg, val_nll, te_nll, beta), flush=True)
        rec["diag_train"] = phc.diagnostics(w, s_train, ctr, args.delta, args.kappa)
        results["arms"][arm] = rec
        (out_dir / "near_threshold.json").write_text(
            json.dumps(results, indent=1, ensure_ascii=False) + "\n")
        if args.save_audit:
            save_audit(out_dir / ("audit_%s_test.npz" % arm), cache["test"],
                       s_test, w, args.delta)
            save_audit(out_dir / ("audit_%s_val.npz" % arm), cache["val"],
                       s_val, w, args.delta)
        print("[near]   diag %s" % json.dumps(rec["diag_train"]), flush=True)

    # Initial active set for the dead-segment audit.
    if args.save_audit:
        save_audit(out_dir / "audit_init_test.npz", cache["test"],
                   s["test"], w0, args.delta)
        save_audit(out_dir / "audit_init_val.npz", cache["val"],
                   s["val"], w0, args.delta)
    it_f.close()
    results["elapsed_sec"] = round(time.time() - t_all, 1)
    (out_dir / "near_threshold.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print("[near] done -> %s" % (out_dir / "near_threshold.json"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
