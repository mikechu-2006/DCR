#!/usr/bin/env python3
"""Unified 10-MLP-seed sched10/val-best readout summary at ep08.

Reads {out_root}/{l128,l512}/ep08/{B,BD3z}/{s00..s09} from the matrix
results.json files produced by fit_radius_readout_matrix.py and reports

  * per-head test/val record, pair and macro NLL: mean, variance, SD (ddof=1),
    min, max, median across the 10 heads;
  * the 10-head score ensemble (val-beta -> test) per (radius, arm);
  * paired per-head and ensemble deltas BD3z-B and L512-L128;
  * val/test head-rank correlation and best_ep lists.

Optionally merges player-cluster bootstrap JSONs (paired_bootstrap_scores.py).

Usage:
  python scripts/analyze_tenseed_sched10_ep08.py \
      --l128 results/e3_e4/headvar/tenseed_sched10_l128ep08 \
      --l512 results/e3_e4/headvar/tenseed_sched10_l512ep08 \
      --bootstrap bd3z_l128=...,bd3z_l512=...,radius_B=...,radius_BD3z=... \
      --out results/e3_e4/headvar/tenseed_sched10_ep08.json \
      --md results/e3_e4/headvar/tenseed_sched10_ep08.md
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ARMS = ("B", "BD3z")
RADII = ("l128", "l512")


def load_results(path: Path):
    obj = json.loads(Path(path).read_text())
    out = {}
    for radius in RADII:
        if radius not in obj:
            continue
        for epoch, per_arm in obj[radius].items():
            for arm, payload in per_arm.items():
                seeds = payload.get("seeds") or []
                if not seeds:
                    continue
                out[(radius, epoch, arm)] = payload
    return out


def stats(vals):
    v = np.asarray(vals, np.float64)
    n = v.size
    return {
        "n": int(n),
        "mean": float(v.mean()),
        "var": float(v.var(ddof=1)) if n > 1 else 0.0,
        "sd": float(v.std(ddof=1)) if n > 1 else 0.0,
        "min": float(v.min()),
        "max": float(v.max()),
        "median": float(np.median(v)),
        "range": float(v.max() - v.min()),
        "values": [float(x) for x in v],
    }


def key_stats(seeds, section, field):
    return [s[section][field] for s in seeds]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l128", required=True)
    ap.add_argument("--l512", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--bootstrap", default="",
                    help="name=path,name=path (bd3z_l128, bd3z_l512, radius_B, radius_BD3z)")
    args = ap.parse_args(argv)

    res = {}
    res.update(load_results(Path(args.l128) / "results.json"))
    res.update(load_results(Path(args.l512) / "results.json"))

    boot = {}
    for item in filter(None, args.bootstrap.split(",")):
        name, p = item.split("=", 1)
        boot[name] = json.loads(Path(p).read_text())

    summary = {"protocol": "sched10 (10-epoch cosine), patience 99, val-best, 10 seeds",
               "units": {}, "contrasts": {}, "bootstrap": boot}

    for radius in RADII:
        for arm in ARMS:
            payload = res[(radius, "ep08", arm)]
            seeds = payload["seeds"]
            assert len(seeds) == 10, f"{radius}/{arm}: {len(seeds)} seeds"
            entry = {
                "test_record": stats(key_stats(seeds, "test", "record")),
                "test_pair": stats(key_stats(seeds, "test", "pair")),
                "test_macro": stats(key_stats(seeds, "test", "macro")),
                "val_record": stats(key_stats(seeds, "val", "record")),
                "ensemble": payload["ensemble"]["test"],
                "ensemble_val": payload["ensemble"]["val"],
                "best_ep": [int(s["best_ep"]) for s in seeds],
                "betas": [float(s["beta"]) for s in seeds],
                "val_test_spearman": (
                    None if len(set(key_stats(seeds, "val", "record"))) < 2 else
                    float(spearmanr(key_stats(seeds, "val", "record"),
                                    key_stats(seeds, "test", "record")).statistic)
                ),
            }
            summary["units"][f"{radius}/{arm}"] = entry

    # paired per-head + ensemble deltas
    for radius in RADII:
        seeds_b = res[(radius, "ep08", "B")]["seeds"]
        seeds_d = res[(radius, "ep08", "BD3z")]["seeds"]
        d = np.asarray(key_stats(seeds_d, "test", "record")) - np.asarray(
            key_stats(seeds_b, "test", "record"))
        summary["contrasts"][f"{radius}: BD3z-B (test record)"] = {
            "per_head": stats(d),
            "ensemble": float(res[(radius, "ep08", "BD3z")]["ensemble"]["test"]["record"]
                              - res[(radius, "ep08", "B")]["ensemble"]["test"]["record"]),
            "n_heads_negative": int((d < 0).sum()),
        }
    for arm in ARMS:
        seeds_128 = res[("l128", "ep08", arm)]["seeds"]
        seeds_512 = res[("l512", "ep08", arm)]["seeds"]
        d = np.asarray(key_stats(seeds_512, "test", "record")) - np.asarray(
            key_stats(seeds_128, "test", "record"))
        summary["contrasts"][f"{arm}: L512-L128 (test record)"] = {
            "per_head": stats(d),
            "ensemble": float(res[("l512", "ep08", arm)]["ensemble"]["test"]["record"]
                              - res[("l128", "ep08", arm)]["ensemble"]["test"]["record"]),
            "n_heads_negative": int((d < 0).sum()),
        }

    Path(args.out).write_text(json.dumps(summary, indent=1) + chr(10))

    # markdown
    L = []
    L.append("# Ep08 unified 10-seed readout (sched10 / val-best)\n")
    L.append("Protocol: 10 MLP seeds (0-9), cosine LR schedule of 10 epochs, no early stop "
             "(patience 99), val-best epoch; frozen ep08 encoders; "
             "test record NLL at val-beta. Ensemble = chart-wise mean of 10 head scores, "
             "beta refit on val.\n")
    L.append("## Per-head (10 seeds) and ensemble\n")
    L.append("| unit | head mean | SD | var | min | max | ensemble test | ens val | best_ep |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for radius in RADII:
        for arm in ARMS:
            e = summary["units"][f"{radius}/{arm}"]
            tr = e["test_record"]
            L.append("| {}/{} | {:.6f} | {:.6f} | {:.2e} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {} |".format(
                radius, arm, tr["mean"], tr["sd"], tr["var"], tr["min"], tr["max"],
                e["ensemble"]["record"], e["ensemble_val"]["record"], e["best_ep"]))
    L.append("")
    L.append("## Paired contrasts (test record; negative = first/second arm better)\n")
    L.append("| contrast | per-head mean | per-head SD | #heads<0 | ensemble | 95% CI (ensemble) |")
    L.append("|---|---:|---:|---:|---:|---|")
    for name, c in summary["contrasts"].items():
        ci = "n/a"
        bname = None
        if name.startswith("l128: BD3z-B"):
            bname = "bd3z_l128"
        elif name.startswith("l512: BD3z-B"):
            bname = "bd3z_l512"
        elif name.startswith("B: L512-L128"):
            bname = "radius_B"
        elif name.startswith("BD3z: L512-L128"):
            bname = "radius_BD3z"
        if bname and bname in boot:
            arm = "l512" if "L512-L128" in name else "BD3z"
            d = boot[bname]["arms"].get(arm, {}).get("delta_vs_ref", {}).get("record")
            if d:
                ci = "[{:.6f}, {:.6f}]".format(*d["ci95"])
        L.append("| {} | {:+.6f} | {:.6f} | {}/10 | {:+.6f} | {} |".format(
            name, c["per_head"]["mean"], c["per_head"]["sd"],
            c["n_heads_negative"], c["ensemble"], ci))
    L.append("")
    L.append("## Notes\n")
    L.append("- Per-head SD is the SD of the 10 single-head test records (ddof=1); "
             "the ensemble is not the mean of the records and is expected to be lower.")
    L.append("- Seeds are paired across arms and radii (same init and pair-shuffle stream "
             "per seed), so the per-head deltas are paired.")
    for radius in RADII:
        for arm in ARMS:
            e = summary["units"][f"{radius}/{arm}"]
            L.append(f"- {radius}/{arm}: val-test head Spearman = "
                     f"{e['val_test_spearman']:.3f}")
    Path(args.md).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
