#!/usr/bin/env python3
"""pool_ablation_compare -- paired Delta NLL between pooling variants.

Reads the outputs of scripts/probe_pool_ablation.py (d_<pool>_test.parquet and
pool_ablation.json) and evaluates every variant on exactly the same test pairs
at its saved val-fitted beta, then bootstraps the paired difference over
player_id_base clusters.

    python scripts/pool_ablation_compare.py \
        --pool-json results/d2v_e1_e3/h4c/a20d/pool_ablation_note/s1/pool_ablation.json \
        --d-dir     results/d2v_e1_e3/h4c/a20d/pool_ablation_note/s1 \
        --split-table data/processed/step1_h4c_s1.parquet \
        --reference meanl2 \
        --pairs noteweightl2:meanl2,noteweight:mean,noteweightl2:nonemptyl2 \
        --bootstrap 2000 \
        --out results/d2v_e1_e3/h4c/a20d/pool_ablation_note/s1/pool_paired.json

Delta is NLL(A) - NLL(B) in nats per comparison; negative means A is better.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import rank_metrics as rm  # noqa: E402


def encode_split(df: pd.DataFrame, map_index: dict):
    item = df["beatmap_id"].map(map_index).to_numpy(np.int32)
    perf = (-df["loss"].astype(np.float64)).to_numpy()
    players = np.sort(df["player_id"].unique())
    pidx = {int(p): i for i, p in enumerate(players)}
    pi = df["player_id"].map(pidx).to_numpy(np.int32)
    base = (df["player_id_base"] if "player_id_base" in df
            else df["player_id"])
    tmp = pd.DataFrame({"pi": pi, "base": base.to_numpy()})
    idx = tmp.groupby("pi").indices
    groups = [np.asarray(idx[i]) for i in range(len(players))]
    clusters = (tmp.groupby("pi")["base"].first()
                .reindex(range(len(players))).to_numpy())
    cidx, _ = pd.factorize(np.asarray(clusters, dtype=np.int64), sort=True)
    return item, perf, groups, cidx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-json", required=True)
    ap.add_argument("--d-dir", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--reference", default="meanl2")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()

    meta = json.loads(Path(args.pool_json).read_text())
    pools = meta["pools"]
    df = pd.read_parquet(args.split_table)
    df = df[df[args.split_col] == "test"].reset_index(drop=True)
    ddir = Path(args.d_dir)

    available = {}
    for p in pools:
        f = ddir / f"d_{p}_test.parquet"
        if f.exists():
            available[p] = pd.read_parquet(f)
    if not available:
        raise SystemExit(f"no d_*_test.parquet under {ddir}")
    common = None
    for p, t in available.items():
        ids = pd.Index(t["beatmap_id"].unique())
        common = ids if common is None else common.intersection(ids)
    df = df[df["beatmap_id"].isin(common)].reset_index(drop=True)
    maps = np.sort(df["beatmap_id"].unique())
    map_index = {int(m): i for i, m in enumerate(maps)}
    item, perf, groups, cidx = encode_split(df, map_index)
    n_clusters = int(cidx.max()) + 1 if cidx.size else 0
    tab = rm.build_pair_table(groups, item, perf, len(maps))
    print("[compare] rows=%d charts=%d pairs=%d comparisons=%d clusters=%d"
          % (len(df), len(maps), tab.n_pairs, tab.n_instances, n_clusters),
          flush=True)

    per = {}
    for p, t in available.items():
        d = (t.drop_duplicates("beatmap_id").set_index("beatmap_id")["d"]
             .reindex(maps).to_numpy(np.float64))
        if not np.isfinite(d).all():
            raise SystemExit(f"{p}: missing d values for {np.isnan(d).sum()} charts")
        beta = float(pools[p]["beta"])
        g = beta * d
        nll, n = rm.nll_by_cluster(groups, item, perf, g, cidx, n_clusters)
        u = g[tab.ub] - g[tab.ua]
        from scipy.special import expit
        s = np.clip(expit(u), 1e-15, 1.0 - 1e-15)
        ll_pair = -(tab.n_ab * np.log(s) + tab.n_ba * np.log(1.0 - s))
        per[p] = {"nll": nll, "n": n, "beta": beta,
                  "rate": float(nll.sum() / max(n.sum(), 1.0)),
                  "saved": float(pools[p]["test_nll"]),
                  "ll_pair": ll_pair, "cnt_pair": tab.n_ab + tab.n_ba}
        print("  %-20s nll=%.6f (saved %.6f) beta=%.4f"
              % (p, per[p]["rate"], per[p]["saved"], beta), flush=True)

    ref = args.reference
    if ref not in per:
        raise SystemExit(f"reference {ref!r} not in {sorted(per)}")
    specs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    if not specs:
        specs = [f"{p}:{ref}" for p in per if p != ref]

    rng = np.random.default_rng(args.seed)
    out = {"meta": {"pool_json": str(args.pool_json), "d_dir": str(args.d_dir),
                    "split_table": str(args.split_table),
                    "n_rows": int(len(df)), "n_charts": int(len(maps)),
                    "n_pairs": int(tab.n_pairs),
                    "n_instances": int(tab.n_instances),
                    "n_clusters": int(n_clusters),
                    "bootstrap": int(args.bootstrap), "seed": int(args.seed)},
           "pools": {p: {k: per[p][k] for k in ("rate", "beta", "saved")}
                     for p in per},
           "pairs": {}}
    for spec in specs:
        a, b = [x.strip() for x in spec.split(":")]
        if a not in per or b not in per:
            raise SystemExit(f"pair {spec}: pool not found")
        point = float(per[a]["rate"] - per[b]["rate"])
        deltas, ca, cb = [], [], []
        for _ in range(int(args.bootstrap)):
            draw = rng.integers(0, n_clusters, n_clusters)
            mult = np.bincount(draw, minlength=n_clusters).astype(np.float64)
            na = float((per[a]["n"] * mult).sum())
            nb = float((per[b]["n"] * mult).sum())
            if na <= 0 or nb <= 0:
                continue
            ra = float((per[a]["nll"] * mult).sum()) / na
            rb = float((per[b]["nll"] * mult).sum()) / nb
            deltas.append(ra - rb)
            ca.append(ra)
            cb.append(rb)
        dlt = np.asarray(deltas)
        # Chart-cluster bootstrap, same multiplicative-weight convention as
        # scripts/rank_paired_delta.py: a pair is weighted by mult[a]*mult[b].
        n_charts = len(maps)
        dlt_c = []
        for _ in range(int(args.bootstrap)):
            draw = rng.integers(0, n_charts, n_charts)
            mult = np.bincount(draw, minlength=n_charts).astype(np.float64)
            w = mult[tab.ua] * mult[tab.ub]
            den = float((w * per[a]["cnt_pair"]).sum())
            if den <= 0:
                continue
            dlt_c.append(float((w * per[a]["ll_pair"]).sum() / den
                               - (w * per[b]["ll_pair"]).sum() / den))
        dlt_c = np.asarray(dlt_c)
        out["pairs"][spec] = {
            "delta": point,
            "ci": [float(np.percentile(dlt, 2.5)),
                   float(np.percentile(dlt, 97.5))],
            "ci_chart": [float(np.percentile(dlt_c, 2.5)),
                         float(np.percentile(dlt_c, 97.5))] if dlt_c.size else None,
            "p_delta_lt_0": float((dlt < 0).mean()) if dlt.size else None,
            "nll_a": float(per[a]["rate"]), "nll_b": float(per[b]["rate"]),
            "n_a": int(per[a]["n"].sum()), "n_b": int(per[b]["n"].sum()),
        }
        print("[pair] %-34s delta=%+.6f playerCI=[%+.6f,%+.6f] "
              "chartCI=[%+.6f,%+.6f] P(<0)=%.3f"
              % (spec, point, out["pairs"][spec]["ci"][0],
                 out["pairs"][spec]["ci"][1],
                 out["pairs"][spec]["ci_chart"][0],
                 out["pairs"][spec]["ci_chart"][1],
                 out["pairs"][spec]["p_delta_lt_0"]), flush=True)

    out["meta"]["seconds"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
