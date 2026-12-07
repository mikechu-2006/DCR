#!/usr/bin/env python3
"""Evaluate the a20d pretraining-objective ablation (RECON vs D2V vs legacy).

Implements the rank-v1 conventions directly (pair / record / macro NLL with
q = sigmoid(beta (d_j - d_i)), ties 0.5, beta fitted on the calibration split
and frozen) plus a player_id_base-clustered paired bootstrap for the three
contrasts:

    D2V - RECON        (primary: objective effect under the new masking)
    D2V_LEGACY - RECON (old recipe vs the new reconstruction baseline)
    D2V - D2V_LEGACY   (masking / protocol change under the same objective)

The pilot stage only reads val: --calib val_cal, --split val_gate.  Test needs
--stage test and a lock file, so a pilot run cannot leak test metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("recon", "d2v", "d2v_legacy")
PAIRS = (("d2v", "recon"), ("d2v_legacy", "recon"), ("d2v", "d2v_legacy"),
         ("recon", "random"), ("d2v", "random"))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="experiment root (stage runs live here)")
    ap.add_argument("--stage", choices=["pilot", "test"], default="pilot")
    ap.add_argument("--budget", default="1m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-table", default="data/processed/step1_h4c_s1.parquet")
    ap.add_argument("--val-split", default=None, help="val_split.json (default root/prep)")
    ap.add_argument("--calib", choices=["val_cal", "val"], default="val_cal")
    ap.add_argument("--split", choices=["val_gate", "val", "test"], default="val_gate")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--beta-max", type=float, default=1e3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def nll_pairs(beta: float, dd: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = beta * dd
    return np.logaddexp(0.0, z) - y * z


def fit_beta(segs: list[dict], weights: np.ndarray, beta_max: float) -> float:
    """1-D convex minimisation of the weighted pair NLL, bisection on the slope."""
    def obj_grad(beta: float):
        f, g = 0.0, 0.0
        for s, w in zip(segs, weights):
            z = beta * s["dd"]
            e = np.exp(-np.abs(z))
            # d/dz logaddexp(0,z) = sigmoid(z); stable form
            sig = np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
            f += w * float((np.logaddexp(0.0, z) - s["y"] * z).sum())
            g += w * float(((sig - s["y"]) * s["dd"]).sum())
        return f, g

    lo, hi = 0.0, float(beta_max)
    _, g0 = obj_grad(lo)
    if g0 >= 0:
        return 0.0
    _, g1 = obj_grad(hi)
    if g1 < 0:  # still decreasing at the bound -> boundary optimum
        return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        _, g = obj_grad(mid)
        if g > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


def load_segments(df: pd.DataFrame, dmap: dict[int, float]) -> tuple[list[dict], np.ndarray]:
    """One dict per player_id segment with pair arrays and record counts."""
    segs, clusters = [], []
    for (pid, cid), g in df.groupby(["player_id", "player_id_base"], sort=False):
        b = g["beatmap_id"].to_numpy()
        d = np.array([dmap.get(int(x), np.nan) for x in b], np.float64)
        loss = g["loss"].to_numpy(np.float64)
        ok = np.isfinite(d)
        b, d, loss = b[ok], d[ok], loss[ok]
        if d.size < 2:
            continue
        ii, jj = np.triu_indices(d.size, 1)
        y = np.where(loss[ii] < loss[jj], 1.0,
                     np.where(loss[ii] == loss[jj], 0.5, 0.0))
        segs.append({"player": int(pid), "cluster": int(cid), "l": float(d.size),
                     "dd": (d[jj] - d[ii]), "y": y,
                     "n": float(ii.size)})
        clusters.append(int(cid))
    return segs, np.asarray(clusters, dtype=np.int64)


def seg_stats(segs: list[dict], beta: float) -> dict[str, np.ndarray]:
    n = np.array([s["n"] for s in segs])
    l = np.array([s["l"] for s in segs])
    sn = np.array([float(nll_pairs(beta, s["dd"], s["y"]).sum()) for s in segs])
    return {"n": n, "l": l, "sn": sn}


def aggregate(st: dict[str, np.ndarray], w: np.ndarray | None, conv: str) -> float:
    if w is None:
        w = np.ones_like(st["n"])
    sn, n, l = st["sn"] * w, st["n"] * w, st["l"] * w
    if conv == "pair":
        return float(sn.sum() / n.sum())
    if conv == "record":
        return float((l * sn / n).sum() / l.sum())
    if conv == "macro":
        return float((sn / n).sum() / len(sn))
    raise ValueError(conv)


def boot_metric(st: dict[str, np.ndarray], seg_cluster: np.ndarray, counts: np.ndarray,
                conv: str) -> float:
    """Segment-level metric with cluster resample weights (record weights kept)."""
    w = counts[seg_cluster].astype(np.float64)
    sn, n, l = st["sn"] * w, st["n"] * w, st["l"] * w
    if conv == "pair":
        return float(sn.sum() / max(n.sum(), 1e-12))
    mean = st["sn"] / st["n"]
    if conv == "record":
        return float((l * mean).sum() / max(l.sum(), 1e-12))
    return float((mean * w).sum() / max(w.sum(), 1e-12))


def _avg_rank(x: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    avg = (cum - cnt + 1 + cum) / 2.0
    return avg[inv]


def spearman_report(df: pd.DataFrame, dmap: dict[int, float], min_l: int = 10) -> dict:
    """Per-player Spearman(d, -loss); l-weighted and macro, min_l charts."""
    num = den = 0.0
    rhos = []
    lw = []
    for _, g in df.groupby("player_id", sort=False):
        d = np.array([dmap.get(int(x), np.nan) for x in g.beatmap_id], np.float64)
        loss = g.loss.to_numpy(np.float64)
        ok = np.isfinite(d)
        d, loss = d[ok], loss[ok]
        if d.size < min_l:
            continue
        rd, rl = _avg_rank(d), _avg_rank(loss)
        if rd.std() == 0 or rl.std() == 0:
            continue
        rho = float(np.corrcoef(rd, rl)[0, 1])
        if not np.isfinite(rho):
            continue
        rhos.append(rho)
        lw.append(float(d.size))
    if not rhos:
        return {"spearman_lw": None, "spearman_macro": None, "n_players": 0}
    lw = np.asarray(lw)
    return {"spearman_lw": float(np.dot(lw, rhos) / lw.sum()),
            "spearman_macro": float(np.mean(rhos)), "n_players": len(rhos)}


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.root)
    prep = root / "prep"
    if args.stage == "pilot" and args.split == "test":
        raise SystemExit("pilot stage refuses the test split")
    if args.stage == "test":
        lock = root / "lock_test.json"
        if not lock.exists():
            raise SystemExit(f"test read requires {lock} (frozen config + criteria)")
    val_split = json.loads(Path(args.val_split or prep / "val_split.json").read_text())
    df = pd.read_parquet(args.split_table,
                         columns=["beatmap_id", "player_id", "player_id_base", "split", "loss"])
    if args.split == "test":
        ev = df[df.split == "test"].copy()
    elif args.split == "val_gate":
        ev = df[(df.split == "val") & df.player_id_base.isin(set(val_split["gate"]))].copy()
    else:
        ev = df[df.split == "val"].copy()
    if args.calib == "val_cal":
        cal = df[(df.split == "val") & df.player_id_base.isin(set(val_split["cal"]))].copy()
    else:
        cal = df[df.split == "val"].copy()
    arms = [a for a in args.arms.split(",") if a]
    scores = {}
    for arm in arms:
        p = root / "ft_score" / arm / f"seed{args.seed}" / args.budget / f"d_{'test' if args.split == 'test' else 'val'}.parquet"
        if not p.exists():
            raise SystemExit(f"missing scores: {p}")
        s = pd.read_parquet(p)
        scores[arm] = dict(zip(s.beatmap_id.astype(int), s.d.astype(float)))
        print(f"[eval] {arm}: {len(scores[arm])} charts", flush=True)

    cal_segs = {a: load_segments(cal, scores[a])[0] for a in arms}
    ev_segs = {a: load_segments(ev, scores[a]) for a in arms}
    convs = ("pair", "record", "macro")
    betas, point = {}, {}
    for a in arms:
        segs = cal_segs[a]
        betas[a] = {}
        for conv in convs:
            if conv == "pair":
                w = np.ones(len(segs))
            elif conv == "record":
                w = np.array([s["l"] / s["n"] for s in segs])
            else:
                w = np.array([1.0 / s["n"] for s in segs])
            betas[a][conv] = fit_beta(segs, w, args.beta_max)
        point[a] = {}
        for conv in convs:
            st = seg_stats(ev_segs[a][0], betas[a][conv])
            point[a][conv] = aggregate(st, None, conv)
        point[a].update(spearman_report(ev, scores[a]))
        print(f"[eval] {a}: beta={ {k: round(v, 4) for k, v in betas[a].items()} } "
              f"point={ {k: round(v, 6) for k, v in point[a].items() if isinstance(v, float)} }",
              flush=True)

    # paired bootstrap, shared cluster resamples, beta frozen
    report = {"stage": args.stage, "budget": args.budget, "split": args.split,
              "calib": args.calib, "n_boot": args.bootstrap, "arms": arms,
              "betas": betas, "point": point, "pairs": {}, "coverage": {}}
    for a in arms:
        segs, clusters = ev_segs[a]
        report["coverage"][a] = {"n_segments": len(segs),
                                 "n_records": int(sum(s["l"] for s in segs)),
                                 "n_pairs": int(sum(s["n"] for s in segs)),
                                 "n_charts": int(ev.beatmap_id.isin(scores[a]).sum()),
                                 "n_charts_eval": int(ev.beatmap_id.nunique())}
    if args.bootstrap > 0:
        rng = np.random.default_rng(args.boot_seed)
        all_clusters = sorted(set().union(*[set(ev_segs[a][1].tolist()) for a in arms]))
        cmap = {c: i for i, c in enumerate(all_clusters)}
        cs = {a: {} for a in arms}
        for a in arms:
            segs, clusters = ev_segs[a]
            ci = np.array([cmap[c] for c in clusters])
            for conv in convs:
                cs[a][conv] = (seg_stats(segs, betas[a][conv]), ci)
        deltas = {f"{x}-{y}": {conv: [] for conv in convs} for x, y in PAIRS if x in arms and y in arms}
        for _ in range(args.bootstrap):
            idx = rng.integers(0, len(all_clusters), len(all_clusters))
            counts = np.bincount(idx, minlength=len(all_clusters)).astype(np.float64)
            m = {a: {conv: boot_metric(cs[a][conv][0], cs[a][conv][1], counts, conv)
                     for conv in convs} for a in arms}
            for key, per_conv in deltas.items():
                x, y = key.split("-")
                for conv in convs:
                    per_conv[conv].append(m[x][conv] - m[y][conv])
        for key, per_conv in deltas.items():
            report["pairs"][key] = {}
            for conv, vals in per_conv.items():
                v = np.asarray(vals)
                report["pairs"][key][conv] = {
                    "mean": float(v.mean()),
                    "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                    "p_lt_0": float((v < 0).mean()),
                }
    out = Path(args.out) if args.out else root / "eval" / f"{args.stage}_{args.split}_{args.budget}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    print(f"[eval] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
