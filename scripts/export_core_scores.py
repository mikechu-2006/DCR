#!/usr/bin/env python3
"""export_core_scores -- per-core d, s, r for the test split (E2 snapshot).

Recomputes the noteweight init w0 exactly as probe_history_core.py does
(same seed/pairs), loads the saved E2 head, and writes a compact per-core table
for the Sunny-correlation diagnostics.

Example:
  python scripts/export_core_scores.py --core-cache data/processed/h4c_a20d_core_states \
    --split-table data/processed/step1_h4c_s1.parquet \
    --w-e2 results/.../history_core_scores/s1/w_e2.npy \
    --out results/.../history_core_scores/s1/core_test_e2.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import probe_threshold_pool as ptp  # noqa: E402
from probe_history_core import chart_mean, load_cores, s_e2  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-cache", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--w-e2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kappa", type=float, default=3.0)
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--f-rest", type=float, default=0.0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    df = pd.read_parquet(a.split_table)
    ctr = load_cores(Path(a.core_cache), "train")
    cte = load_cores(Path(a.core_cache), "test")
    tr = df[df.split == "train"].copy()
    tr = tr[tr.beatmap_id.isin(set(int(c) for c in ctr["chart_ids"]))]
    pos_tr = {int(c): i for i, c in enumerate(ctr["chart_ids"])}
    items = tr.beatmap_id.map(pos_tr).to_numpy(np.int64)
    loss_tr = tr.loss.to_numpy(np.float64)
    groups = [np.asarray(g) for g in tr.groupby("player_id", sort=False).indices.values()]
    rng = np.random.default_rng(a.seed)
    ia, ib, y, total = ptp.sample_pairs(items, loss_tr, groups, a.fit_pairs, rng)
    print("[exp] fit pairs %d / %d" % (len(y), total), flush=True)
    Xnw = chart_mean(ctr["h"], ctr["p"], ctr["ptr"])
    w0, obj0 = ptp.fit_logistic(Xnw, np.zeros(len(Xnw)), ia, ib, y, 1e-3)
    print("[exp] w0 obj=%.6f |w|=%.4f" % (obj0, np.linalg.norm(w0)), flush=True)
    w_e2 = np.load(a.w_e2).astype(np.float64)
    d = ptp.token_scores(cte["h"], w_e2).astype(np.float64)
    d0 = ptp.token_scores(cte["h"], w0).astype(np.float64)
    s = s_e2(cte, d0, a.kappa, a.tau, a.f_rest)
    r = d + s
    bid = np.repeat(cte["chart_ids"], np.diff(cte["ptr"]))
    out = pd.DataFrame({"beatmap_id": bid, "core_idx": cte["core_idx"] if "core_idx" in cte else np.arange(len(d)),
                        "t_ms": cte["t"], "n": cte["p"], "d": d, "s": s, "r": r})
    out.to_parquet(a.out, index=False)
    np.save(str(Path(a.out).with_suffix(".w0.npy")), w0.astype(np.float32))
    print("[exp] wrote %s rows=%d" % (a.out, len(out)), flush=True)
    print("[exp] d mean=%.3f std=%.3f | s mean=%.3f pos=%.3f sat=%.3f" %
          (d.mean(), d.std(), s.mean(), (s > 0).mean(), (s > 0.99 * a.kappa).mean()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
