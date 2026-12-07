#!/usr/bin/env python3
"""Dump frozen B readout scores for every split (E3 baseline s_B).

The matrix pipeline only saves val/test scores; the E3 residual heads need the
frozen B score of every *train* chart as well.  This script replays the exact
matrix recipe from the saved artefacts (feature_stats.npz + w_A.npy + the
per-seed head.pt), writes canonical-order score parquets for train/val/test and
checks that the val/test values match the matrix outputs.

Usage:
  python scripts/e3_dump_b_scores.py --matrix-root results/e3_e4/matrix_l512_ep08 \
      --emb-dir results/e3_e4/emb --out-dir results/e3_e4/b_scores
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_radius_readout_matrix import MLP, whiten  # noqa: E402

LEG_ARM = "l512/ep08"


def log(msg):
    print("[b-dump] " + str(msg), flush=True)


def main():
    ap = argparse.ArgumentParser(description="dump frozen B scores for E3")
    ap.add_argument("--matrix-root", type=Path, required=True)
    ap.add_argument("--unit", default=LEG_ARM)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    unit = args.matrix_root / args.unit
    stats = np.load(unit / "feature_stats.npz")
    mu, sd = stats["mu"].astype(np.float64), stats["sd"].astype(np.float64)
    w_a = np.load(unit / "A" / "w_A.npy").astype(np.float64)
    seeds = [int(s) for s in args.seeds.split(",")]
    dim = int(w_a.size)
    models = []
    for seed in seeds:
        head = torch.load(unit / "B" / ("s%02d" % seed) / "head.pt",
                          map_location="cpu", weights_only=False)
        sd_ = head["state_dict"]
        net = MLP(dim, 128)
        net.load_state_dict({k[2:]: v for k, v in sd_.items() if k.startswith("f.")})
        net.eval()
        models.append(net)
        log("loaded B seed=%d best_ep=%s" % (seed, head.get("meta", {}).get("best_ep")))
    res = {}
    for split in ("train", "val", "test"):
        z = np.load(args.emb_dir / ("emb_%s.npz" % split))
        ids = z["ids"].astype(np.int64)
        zz = whiten(z["z"].astype(np.float64))
        zz = (zz - mu) / sd
        base = zz @ w_a
        with torch.no_grad():
            zt = torch.as_tensor(zz, dtype=torch.float32)
            per = [net(zt).numpy().astype(np.float64) for net in models]
        ens = np.mean(per, axis=0) + base
        res[split] = {"ids": ids, "x": ens}
        pd.DataFrame({"beatmap_id": ids, "x": ens}).to_parquet(
            out / ("b_scores_%s.parquet" % split), index=False)
        log("%s charts=%d mean=%.6f std=%.6f" % (split, ids.size, ens.mean(), ens.std()))
        if split in ("val", "test"):
            got = res[split]
            ref = pd.read_parquet(unit / "B" / "ensemble" / ("scores_%s.parquet" % split))
            ref = ref.set_index("beatmap_id")["x"].reindex(got["ids"]).to_numpy(np.float64)
            d = np.abs(ref - got["x"])
            log("%s check vs matrix ensemble: max|d|=%.3e mean|d|=%.3e"
                % (split, float(np.nanmax(d)), float(np.nanmean(d))))
            if not np.isfinite(d).all() or np.nanmax(d) > 1e-4:
                raise SystemExit("B replay does not match the matrix ensemble")
    meta = {"matrix_root": str(args.matrix_root), "unit": args.unit,
            "emb_dir": str(args.emb_dir), "seeds": seeds, "dim": dim}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + chr(10))
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
