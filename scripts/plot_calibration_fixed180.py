#!/usr/bin/env python3
"""Reliability diagram for fixed-180 test pairs (DCR / Sunny / CM3P)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from master_table_fixed180 import fit_beta, weights
from reproduce_report import ROOT, SCORES, SPLIT, comparison_inputs, read_records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/report")
    ap.add_argument("--figure", type=Path, default=ROOT / "report/figures/calibration.pdf")
    args = ap.parse_args()

    scores, comparisons, _, coverage = comparison_inputs(
        read_records(args.split), pd.read_csv(args.scores, float_precision="round_trip"),
    )
    val, test = comparisons["val"], comparisons["test"]
    val_weights = weights("record", val["pn"], val["n_players"])
    test_weights = weights("record", test["pn"], test["n_players"])
    y = test["y"]
    print(f"test pairs={len(y)} charts={coverage['test']['charts']}")

    rows = []
    for name, column in {"DCR": "dcr_16", "Sunny": "sunny", "CM3P": "cm3p"}.items():
        dv, dt = scores["val"][column].to_numpy(), scores["test"][column].to_numpy()
        beta = fit_beta(dv, val["ia"], val["ib"], val["y"], val_weights)
        logits = beta * (dt[test["ib"]] - dt[test["ia"]])
        q = expit(logits)
        edges = np.quantile(q, np.linspace(0, 1, args.bins + 1))
        edges[-1] += 1e-9
        bin_id = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, args.bins - 1)
        for b in range(args.bins):
            m = bin_id == b
            if not m.any():
                continue
            wb = test_weights[m]
            p = float(np.sum(wb * y[m]) / np.sum(wb))
            qbar = float(np.sum(wb * q[m]) / np.sum(wb))
            n_eff = float(np.sum(wb) ** 2 / np.sum(wb ** 2))
            se = np.sqrt(max(p * (1 - p), 1e-12) / max(n_eff, 1e-9))
            rows.append(dict(method=name, bin=b, n=int(m.sum()), n_eff=n_eff,
                             q_mean=qbar, y_mean=p, ci_lo=p - 1.96 * se, ci_hi=p + 1.96 * se,
                             beta=beta))
        nll = np.average(np.logaddexp(0, logits) - y * logits, weights=test_weights)
        print(f"{name}: beta={beta:.4f} weighted_nll={nll:.6f}")

    out = pd.DataFrame(rows)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "calibration.csv", index=False)
    print("wrote", out_dir / "calibration.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 9,
        "axes.linewidth": 0.6,
    })
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    styles = {"DCR": ("o", "-", "#1b1b1b"), "Sunny": ("s", "--", "#6b6b6b"), "CM3P": ("^", ":", "#9a9a9a")}
    for name in ["DCR", "Sunny", "CM3P"]:
        sub = out[out.method == name]
        if sub.empty:
            continue
        marker, ls, color = styles[name]
        ax.plot(sub.q_mean, sub.y_mean, marker=marker, linestyle=ls,
                color=color, ms=3.4, lw=1.1, label=name)
    ax.plot([0, 1], [0, 1], color="0.75", lw=0.8, zorder=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability of higher accuracy")
    ax.set_ylabel("Observed fraction of higher accuracy")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout(pad=0.3)

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure)
    print("wrote", args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
