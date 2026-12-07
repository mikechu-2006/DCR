#!/usr/bin/env python3
"""trace_threshold_active_set -- record the per-position curve and the active
judgement share through the Stage A active-set loop.

Stages:
  1. noteweight init (A = all scoring tokens; the starting point)
  2. first fixed-A_c convex logistic, using A_0 from the noteweight head at delta
  3. subsequent A_c re-selections (fixed-A convex logistic each time)
  4. final exact L-BFGS polish

For every stage and every 16 s-window token-position segment we report:
  - the p-weighted mean of (d_i - chart notemean): the position curve
  - the segment's share of the *active* judgement mass: the direct influence
  - the segment's own active fraction and its share of total judgement mass

The fit's A_used and the re-selected A_new are both reported, because the
gradient of a stage uses A_used while the next stage selects A_new.

Example:
    python scripts/trace_threshold_active_set.py \
      --token-cache data/processed/h4c_a20d_token_states \
      --split-table data/processed/step1_h4c_s1.parquet \
      --w-noteweight results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/w_noteweight_l0.001.npy \
      --delta 0.1 --lam 1e-3 --fit-pairs 4001284 \
      --max-outer 8 --polish-steps 30 \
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
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import probe_threshold_pool as ptp  # noqa: E402

SEGS = [(0, 9), (10, 19), (20, 39), (40, 79), (80, 159), (160, 239),
        (240, 319), (320, 399), (400, 479), (480, 559), (560, 639),
        (640, 719), (720, 759), (760, 799)]


def flat(A):
    """chart_scores returns a list of per-chart bool masks; flatten it."""
    if isinstance(A, (list, tuple)):
        return np.concatenate([np.asarray(a, dtype=bool) for a in A])
    return np.asarray(A, dtype=bool)


def add_tok(cache, root: Path, split: str) -> dict:
    idx = pd.read_parquet(root / split / "index.parquet")
    cache["tok"] = idx.token_idx.to_numpy(np.int32)[: len(cache["p"])]
    return cache


def chart_notemean(cache, d):
    p = cache["p"]
    ptr = cache["ptr"]
    C = len(ptr) - 1
    chart = np.repeat(np.arange(C), np.diff(ptr))
    num = np.bincount(chart, weights=p * d, minlength=C)
    den = np.bincount(chart, weights=p, minlength=C)
    return chart, num / np.maximum(den, 1e-9)


def segments(p, tok, res, A):
    total = float((p * A).sum())
    P = float(p.sum())
    out = []
    for a, b in SEGS:
        m = (tok >= a) & (tok <= b)
        pm = float(p[m].sum())
        am = float((p[m] * A[m]).sum())
        out.append({
            "tok": [int(a), int(b)],
            "p_share": pm / P if P > 0 else 0.0,
            "active_share": am / total if total > 0 else 0.0,
            "active_frac": am / pm if pm > 0 else 0.0,
            "mean_res": float((p[m] * res[m]).sum() / pm) if pm > 0 else 0.0,
            "n_tokens": int(m.sum()),
            "n_active": int(A[m].sum()),
        })
    return out


def val_test(w, val, va, test, te, delta):
    d = ptp.token_scores(val["h"], w)
    dv = ptp.score_charts(d, val["p"], val["win"], val["ptr"], delta)
    beta, vnll = ptp.fit_beta(dv, va[0], va[1], va[2])
    dt = ptp.token_scores(test["h"], w)
    dte = ptp.score_charts(dt, test["p"], test["win"], test["ptr"], delta)
    tnll = ptp.pair_nll(dte, te[0], te[1], te[2], beta)
    x, acts = ptp.chart_scores(d, val["p"], val["ptr"], delta)
    A_flat = flat(acts)
    chart, nm = chart_notemean(val, d)
    res = d - nm[chart]
    vaf = float((val["p"] * A_flat).sum() / max(float(val["p"].sum()), 1e-9))
    return (float(beta), float(vnll), float(tnll),
            segments(val["p"], val["tok"], res, A_flat), vaf)


def stage(w, cache, A_used, delta, lam, ia, ib, y, val, va, test, te, tag):
    p = cache["p"]
    tok = cache["tok"]
    d = ptp.token_scores(cache["h"], w)
    x, acts = ptp.chart_scores(d, p, cache["ptr"], delta)
    A_flat = flat(acts)
    chart, nm = chart_notemean(cache, d)
    res = d - nm[chart]
    loss = ptp.exact_loss_only(w, cache["h"], p, cache["ptr"], ia, ib, y, lam, delta)
    beta, vnll, tnll, val_segs, val_active_frac = val_test(w, val, va, test, te, delta)
    return {
        "stage": tag,
        "w_norm": float(np.linalg.norm(w)),
        "loss": float(loss),
        "n_active": int(A_flat.sum()),
        "p_active": float((p * A_flat).sum()),
        "p_total": float(p.sum()),
        "active_frac": float((p * A_flat).sum() / max(float(p.sum()), 1e-9)),
        "segs_used": segments(p, tok, res, flat(A_used)) if A_used is not None else None,
        "segs_new": segments(p, tok, res, A_flat),
        "val": {"beta": beta, "nll": vnll, "active_frac": val_active_frac,
                "segs": val_segs},
        "test_nll": tnll,
        "acts": acts,
    }


def snapshot(out_dir: Path, delta: float, lam: float, args, stages, t0,
             trace_name: str) -> Path:
    """Write the JSON after every stage so a crash/timeout keeps the partial trace."""
    out = {
        "meta": {"delta": delta, "lam": lam, "fit_pairs": int(args.fit_pairs),
                 "seed": args.seed, "w_noteweight": str(args.w_noteweight),
                 "token_cache": str(args.token_cache), "max_outer": args.max_outer,
                 "polish_steps": args.polish_steps,
                 "elapsed_sec": round(time.time() - t0, 1)},
        "segments": [list(s) for s in SEGS],
        "stages": [{k: v for k, v in s.items() if k != "acts"} for s in stages],
    }
    path = out_dir / trace_name
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token-cache", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--w-noteweight", required=True)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--fit-pairs", type=int, default=4_001_284)
    ap.add_argument("--max-outer", type=int, default=8)
    ap.add_argument("--polish-steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.token_cache)
    cache = {}
    for s in ("train", "val", "test"):
        cache[s] = add_tok(ptp.load_cache(root, s, args.limit_charts), root, s)
        print("[trace] %s tokens=%d" % (s, len(cache[s]["p"])), flush=True)

    df = pd.read_parquet(args.split_table)
    tr = df[df.split == "train"].copy()
    tr = tr[tr.beatmap_id.isin(set(int(c) for c in cache["train"]["chart_ids"]))]
    pos_tr = {int(c): i for i, c in enumerate(cache["train"]["chart_ids"])}
    items = tr.beatmap_id.map(pos_tr).to_numpy(np.int64)
    loss_tr = tr.loss.to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    ia, ib, y, total = ptp.sample_pairs(items, loss_tr, groups,
                                        args.fit_pairs, np.random.default_rng(args.seed))
    pos_va = {int(c): i for i, c in enumerate(cache["val"]["chart_ids"])}
    pos_te = {int(c): i for i, c in enumerate(cache["test"]["chart_ids"])}
    tab_va = df[df.split == "val"]
    tab_va = tab_va[tab_va.beatmap_id.isin(set(pos_va))]
    va = ptp.build_pairs(tab_va, pos_va)
    tab_te = df[df.split == "test"]
    tab_te = tab_te[tab_te.beatmap_id.isin(set(pos_te))]
    te = ptp.build_pairs(tab_te, pos_te)
    print("[trace] fit pairs %d / %d" % (len(y), total), flush=True)

    delta, lam = float(args.delta), float(args.lam)
    w = np.load(args.w_noteweight).astype(np.float64)
    stages = []
    st = stage(w, cache["train"], None, delta, lam, ia, ib, y,
               cache["val"], va, cache["test"], te, "noteweight_init")
    st["a_changed_p"] = 1.0
    stages.append(st)
    np.save(out_dir / "trace_w_init.npy", w.astype(np.float32))
    A = st["acts"].copy()
    print("[trace] init loss=%.5f active_p=%.3f val=%.6f test=%.6f"
          % (st["loss"], st["p_active"], st["val"]["nll"], st["test_nll"]), flush=True)
    trace_name = "active_set_trace_d%03d_l%g.json" % (int(round(delta * 1000)), lam)
    snapshot(out_dir, delta, lam, args, stages, t0, trace_name)

    for it in range(args.max_outer):
        X, off = ptp.active_features(cache["train"]["h"], cache["train"]["p"],
                                     cache["train"]["ptr"], A, delta)
        w_new, _ = ptp.fit_logistic(X, off, ia, ib, y, lam)
        st = stage(w_new, cache["train"], A, delta, lam, ia, ib, y,
                   cache["val"], va, cache["test"], te, "fixedA_%d" % it)
        A_new = st["acts"]
        A_flat, A_new_flat = flat(A), flat(A_new)
        changed_p = float((cache["train"]["p"] * (A_new_flat != A_flat)).sum())
        changed = changed_p / max(float(cache["train"]["p"].sum()), 1e-9)
        st["a_changed_p"] = changed
        st["a_changed_prev"] = changed_p / max(float((cache["train"]["p"] * A_flat).sum()), 1e-9)
        st["a_changed_tokens"] = int((A_new_flat != A_flat).sum())
        stages.append(st)
        np.save(out_dir / ("trace_w_fixedA_%d.npy" % it), w_new.astype(np.float32))
        print("[trace] fixedA_%d loss=%.5f active_p=%.3f A_changed_p=%.4f val=%.6f test=%.6f"
              % (it, st["loss"], st["p_active"], changed, st["val"]["nll"], st["test_nll"]),
              flush=True)
        snapshot(out_dir, delta, lam, args, stages, t0, trace_name)
        w = w_new
        if changed == 0.0:
            break
        A = A_new

    r = minimize(lambda ww: ptp.exact_loss_grad(ww, cache["train"]["h"], cache["train"]["p"],
                                               cache["train"]["ptr"], ia, ib, y, lam, delta),
                 w, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=args.polish_steps, gtol=1e-7, ftol=1e-12))
    st = stage(r.x, cache["train"], A, delta, lam, ia, ib, y,
               cache["val"], va, cache["test"], te, "polish")
    changed_p = float((cache["train"]["p"] * (flat(st["acts"]) != flat(A))).sum())
    st["a_changed_p"] = changed_p / max(float(cache["train"]["p"].sum()), 1e-9)
    st["a_changed_prev"] = changed_p / max(float((cache["train"]["p"] * flat(A)).sum()), 1e-9)
    st["a_changed_tokens"] = int((flat(st["acts"]) != flat(A)).sum())
    stages.append(st)
    np.save(out_dir / "trace_w_final.npy", r.x.astype(np.float32))
    print("[trace] polish loss=%.5f active_p=%.3f val=%.6f test=%.6f"
          % (st["loss"], st["p_active"], st["val"]["nll"], st["test_nll"]), flush=True)

    snapshot(out_dir, delta, lam, args, stages, t0, trace_name)
    print("[trace] done %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
