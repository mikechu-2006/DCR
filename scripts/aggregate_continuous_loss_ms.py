#!/usr/bin/env python3
"""aggregate_continuous_loss_ms -- per-seed and mean±sd summary for the multi-seed run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--arms", default="b0,t0,b2,t2,t2h")
    ap.add_argument("--reference", default="b2")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.root)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ref = args.reference

    rows = []
    per_seed = {}
    for seed in seeds:
        d = root / f"s{seed}"
        metrics = json.loads((d / "metrics.json").read_text())
        paired = json.loads((d / "paired.json").read_text())
        per_seed[seed] = {"metrics": metrics, "paired": paired}
        for arm in arms:
            m = metrics["methods"][arm]
            rec = {
                "seed": seed, "arm": arm,
                "test_pair": float(m["pair"]["nll"]),
                "test_record": float(m["record"]["nll"]),
                "test_macro": float(m["macro"]["nll"]),
                "test_lw": float(m["pair"]["spearman_lw"]),
                "beta": float(m["pair"]["beta"]),
            }
            if arm != ref and arm in paired["paired_vs_ref"]:
                p = paired["paired_vs_ref"][arm]
                rec["delta_pair"] = float(p["pair"]["delta"])
                rec["delta_record"] = float(p["record"]["delta"])
                rec["delta_macro"] = float(p["macro"]["delta"])
                rec["ci_pair"] = p["pair"]["ci95"]
                rec["ci_record"] = p["record"]["ci95"]
                rec["ci_macro"] = p["macro"]["ci95"]
            rows.append(rec)

    summary = {"seeds": seeds, "arms": arms, "reference": ref, "per_arm": {}}
    for arm in arms:
        vals = [r for r in rows if r["arm"] == arm]
        def ms(key):
            a = np.asarray([v[key] for v in vals], dtype=float)
            return [float(a.mean()), float(a.std(ddof=1))] if a.size > 1 else [float(a[0]), 0.0]
        item = {
            "test_pair": ms("test_pair"),
            "test_record": ms("test_record"),
            "test_macro": ms("test_macro"),
            "test_lw": ms("test_lw"),
            "beta": ms("beta"),
        }
        if arm != ref and "delta_pair" in vals[0]:
            item["delta_pair"] = ms("delta_pair")
            item["delta_record"] = ms("delta_record")
            item["delta_macro"] = ms("delta_macro")
            item["delta_pair_per_seed"] = [v["delta_pair"] for v in vals]
            item["delta_pair_ci_per_seed"] = [v["ci_pair"] for v in vals]
            item["n_neg_pair"] = int(sum(v["delta_pair"] < 0 for v in vals))
            item["n_neg_record"] = int(sum(v["delta_record"] < 0 for v in vals))
            item["n_neg_macro"] = int(sum(v["delta_macro"] < 0 for v in vals))
        summary["per_arm"][arm] = item

    (root / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    lines = ["# continuous-loss multi-seed summary", "",
             f"seeds: {seeds}; reference: {ref}", "",
             "| arm | test pair | record | macro | lw | beta | Δpair vs ref (mean±sd) | seeds negative |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        it = summary["per_arm"][arm]
        pair = it["test_pair"]; rec = it["test_record"]; mac = it["test_macro"]
        lw = it["test_lw"]; beta = it["beta"]
        if arm == ref:
            d = "—"; neg = "—"
        else:
            dp = it["delta_pair"]
            d = f"{dp[0]:+.6f} ± {dp[1]:.6f}"
            neg = f"{it['n_neg_pair']}/{len(seeds)}"
        lines.append(
            f"| {arm} | {pair[0]:.6f} ± {pair[1]:.6f} | {rec[0]:.6f} ± {rec[1]:.6f} | "
            f"{mac[0]:.6f} ± {mac[1]:.6f} | {lw[0]:.4f} ± {lw[1]:.4f} | "
            f"{beta[0]:.3f} ± {beta[1]:.3f} | {d} | {neg} |")
    lines += ["", "Per-seed Δpair vs ref:", ""]
    for arm in arms:
        if arm == ref:
            continue
        it = summary["per_arm"][arm]
        lines.append(f"- {arm}: " + ", ".join(f"{x:+.6f}" for x in it["delta_pair_per_seed"]))
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
