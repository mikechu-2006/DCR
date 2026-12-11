#!/usr/bin/env python3
"""Oracle ceiling on the fixed180 test pairs.

Fits one free Bradley-Terry difficulty per chart on the test comparisons
(the theoretical best any per-chart global order can do) and reports the same
metrics as the master table.  Also computes a 2-fold player-cluster
cross-fitted ceiling for reference (the honest out-of-sample number).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from master_table_fixed180 import metrics_for  # noqa: E402
from reproduce_report import SPLIT  # noqa: E402


def build(rows, pos):
    ia, ib, y, pn, base, seg, pres = [], [], [], [], [], [], []
    for k, (pid, g) in enumerate(rows.groupby("player_id", sort=False)):
        ci = np.array([pos[int(b)] for b in g.beatmap_id])
        loss = g.loss.to_numpy(); n = len(ci)
        if n < 2:
            continue
        i, j = np.triu_indices(n, 1)
        ia.append(ci[i]); ib.append(ci[j])
        y.append(np.where(loss[i] < loss[j], 1.0, np.where(loss[i] > loss[j], 0.0, 0.5)))
        pn.append(np.full(len(i), n))
        base.append(np.full(len(i), int(g.player_id_base.iloc[0])))
        seg.append(np.full(len(i), k))
    return dict(ia=np.concatenate(ia).astype(np.int64), ib=np.concatenate(ib).astype(np.int64),
                y=np.concatenate(y), pn=np.concatenate(pn),
                base=np.concatenate(base), player=np.concatenate(seg))


def record_weights(pn):
    return pn / (pn * (pn - 1) / 2.0)


def fit_b(tab, n_charts, maxiter=1500):
    ia, ib, y = tab["ia"], tab["ib"], tab["y"]
    lam = 1e-6

    def f(b):
        z = b[ib] - b[ia]
        loss = np.logaddexp(0.0, z) - y * z
        r = 1.0 / (1.0 + np.exp(-z)) - y
        g = (np.bincount(ib, weights=r, minlength=n_charts) -
             np.bincount(ia, weights=r, minlength=n_charts)) / len(y) + 2 * lam * b
        return float(loss.mean() + lam * b @ b), g

    r = minimize(f, np.zeros(n_charts), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-9, ftol=1e-13))
    b = r.x - r.x.mean()
    print(f"[oracle] nit={r.nit} status={r.status} nll={r.fun:.6f}", flush=True)
    return b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--out", type=Path, default=REPO / "results/report/oracle_ceiling.csv")
    args = ap.parse_args()

    full_records = args.split.suffix == ".parquet"
    sp = pd.read_parquet(args.split) if full_records else pd.read_csv(args.split)
    sp["beatmap_id"] = sp.beatmap_id.astype(np.int64)
    sp["loss"] = sp.loss.astype(np.float64)
    te = sp[sp.split == "test"]
    ids = sorted(set(te.beatmap_id)); pos = {int(b): k for k, b in enumerate(ids)}
    rows = te[te.beatmap_id.isin(pos)]
    tab = build(rows, pos)
    n = len(ids)
    print(f"[oracle] test charts={n} pairs={len(tab['y'])}", flush=True)

    b = fit_b(tab, n)
    test = dict(rows=rows, n_players=rows.player_id.nunique(), **tab)
    m = metrics_for(b, b, test, test, n, pos)
    print(f"[oracle in-sample] record={m['record']:.6f} pair={m['pair']:.6f} "
          f"acc_rec={m['acc_record']:.6f} lw={m['spearman_lw']:.4f}", flush=True)

    # 2-fold player-cluster cross-fit
    rng = np.random.default_rng(20261210)
    bases = np.unique(tab["base"])
    rng.shuffle(bases)
    fold_of = {int(b_): i % 2 for i, b_ in enumerate(bases)}
    fold = np.array([fold_of[int(x)] for x in tab["base"]])
    losses = []; ws = []
    for k in (0, 1):
        tr = fold != k; ev = fold == k
        seen = np.unique(np.concatenate([tab["ia"][tr], tab["ib"][tr]]))
        ok = ev & np.isin(tab["ia"], seen) & np.isin(tab["ib"], seen)
        sub = {key: tab[key][tr] for key in ("ia", "ib", "y")}
        b_k = fit_b(sub, n)
        z = b_k[tab["ib"][ok]] - b_k[tab["ia"][ok]]
        l = np.logaddexp(0.0, z) - tab["y"][ok] * z
        w = record_weights(tab["pn"][ok])
        losses.append(l); ws.append(w)
        print(f"[oracle cv fold{k}] pairs={ok.sum()} nll={np.average(l, weights=w):.6f}", flush=True)
    l = np.concatenate(losses); w = np.concatenate(ws)
    cv = float(np.average(l, weights=w))
    print(f"[oracle cross-fit] record={cv:.6f}", flush=True)

    out = pd.DataFrame([
        {"variant": "in_sample", "record": m["record"], "pair": m["pair"], "macro": m["macro"],
         "chart": m["chart"], "spearman_lw": m["spearman_lw"],
         "spearman_macro": m["spearman_macro"],
         "acc_pair": m["sign_acc"], "acc_record": m["acc_record"],
         "acc_macro": m["acc_macro"], "acc_chart": m["acc_chart"]},
        {"variant": "cross_fit_2fold", "record": cv},
    ])
    if full_records:
        out.loc[0, "spearman_chart"] = m["spearman_chart"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
