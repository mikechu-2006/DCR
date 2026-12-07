#!/usr/bin/env python
"""Fast player-cluster paired bootstrap for per-chart score tables.

Each --score is NAME=VALPATH,TESTPATH.  Computes pair-NLL and record-NLL
(record weights from fit_core_readout.pair_arrays), fits beta on val per arm,
freezes it on test, and bootstraps the paired delta against --ref by
player_id_base clusters.  Per-cluster sums are precomputed, so 2000 reps are fast.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import pair_arrays, fit_beta  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-table", default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--score", action="append", required=True, help="NAME=VALPATH,TESTPATH")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--val-ids", default=None,
                    help="optional val id whitelist for beta calibration")
    ap.add_argument("--test-ids", default=None,
                    help="optional test id whitelist for subgroup evaluation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def load(path):
    d = pd.read_parquet(path)
    if "x" not in d.columns:
        d = d.rename(columns={"score": "x"})
    d = d[["beatmap_id", "x"]].dropna().drop_duplicates("beatmap_id")
    d["beatmap_id"] = d["beatmap_id"].astype(np.int64)
    return d.set_index("beatmap_id")["x"]


def cluster_labels(tab, pp):
    groups = [g for _, g in tab.groupby("player_id", sort=False)]
    base = [int(g["player_id_base"].iloc[0]) for g in groups]
    uniq = {b: i for i, b in enumerate(sorted(set(base)))}
    mapped = np.asarray([uniq[b] for b in base], np.int64)
    return mapped[pp], len(uniq)


def main(argv=None) -> int:
    a = parse_args(argv)
    df = pd.read_parquet(a.split_table)
    scores = {}
    for item in a.score:
        name, paths = item.split("=", 1)
        vp, tp = paths.split(",", 1)
        scores[name] = {"val": load(vp), "test": load(tp)}
    arms = list(scores)
    out = {"ref": a.ref, "arms": {}}
    rng = np.random.default_rng(a.seed)
    for split in ("val", "test"):
        common = None
        for name in arms:
            ids = set(int(x) for x in scores[name][split].index)
            common = ids if common is None else (common & ids)
        common = sorted(common)
        index = {b: i for i, b in enumerate(common)}
        tab = df[df.split == split]
        tab = tab[tab.beatmap_id.isin(index)].reset_index(drop=True)
        if split == "val" and a.val_ids:
            keep = {int(x.strip()) for x in Path(a.val_ids).read_text().splitlines()
                    if x.strip()}
            tab = tab[tab.beatmap_id.astype(int).isin(keep)].reset_index(drop=True)
        if split == "test" and a.test_ids:
            keep = {int(x.strip()) for x in Path(a.test_ids).read_text().splitlines()
                    if x.strip()}
            tab = tab[tab.beatmap_id.astype(int).isin(keep)].reset_index(drop=True)
        # pair_arrays uses chart_index; player groups follow tab's player order
        ia, ib, y, w, pp = pair_arrays(tab, index, 0, a.seed)
        cl, n_cl = cluster_labels(tab, pp)
        out["n_pairs"] = out.get("n_pairs", {})
        out["n_pairs"][split] = int(len(y))
        out["n_clusters"] = out.get("n_clusters", {})
        out["n_clusters"][split] = int(n_cl)
        if split == "val":
            for name in arms:
                x = scores[name][split].reindex(common).to_numpy(np.float32)
                beta, _ = fit_beta(x, ia, ib, y, w)
                out["arms"].setdefault(name, {})["beta"] = float(beta)
            continue
        # test: per-pair loss, pre-aggregate by cluster
        agg = {}
        for name in arms:
            x = scores[name][split].reindex(common).to_numpy(np.float32)
            beta = out["arms"][name]["beta"]
            u = beta * (x[ib] - x[ia])
            loss = np.logaddexp(0.0, u) - y * u
            agg[name] = {
                "swl": np.bincount(cl, weights=w * loss, minlength=n_cl),
                "sw": np.bincount(cl, weights=w, minlength=n_cl),
                "sl": np.bincount(cl, weights=loss, minlength=n_cl),
                "sn": np.bincount(cl, minlength=n_cl).astype(np.float64),
            }
        def nll(name, pick):
            a_ = agg[name]
            return (float(a_["sl"][pick].sum() / max(1.0, a_["sn"][pick].sum())),
                    float(a_["swl"][pick].sum() / max(1e-12, a_["sw"][pick].sum())))
        # point estimates
        allp = np.arange(n_cl)
        for name in arms:
            p, r = nll(name, allp)
            out["arms"][name]["test"] = {"pair_nll": p, "record_nll": r}
        # bootstrap paired deltas
        deltas = {name: {"pair": [], "record": []} for name in arms if name != a.ref}
        for _ in range(a.reps):
            pick = rng.integers(0, n_cl, size=n_cl)
            ref_p, ref_r = nll(a.ref, pick)
            for name in deltas:
                p, r = nll(name, pick)
                deltas[name]["pair"].append(p - ref_p)
                deltas[name]["record"].append(r - ref_r)
        for name, d in deltas.items():
            for metric in ("pair", "record"):
                v = np.asarray(d[metric])
                out["arms"][name].setdefault("delta_vs_ref", {})[metric] = {
                    "mean": float(v.mean()),
                    "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
