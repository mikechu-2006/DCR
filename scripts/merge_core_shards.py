#!/usr/bin/env python3
"""merge_core_shards -- concatenate the shard_*/{train,val,test} core caches.

Shards are contiguous slices of the sorted chart-id list, so concatenating in
shard order preserves the (beatmap_id) grouping the loader expects.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    man = {"root": str(root), "num_shards": args.num_shards, "splits": {}}
    for split in ("train", "val", "test"):
        parts, idxs, ncharts = [], [], 0
        for k in range(args.num_shards):
            d = root / ("shard_%d" % k) / split
            if not (d / "h.bin").exists() or not (d / "index.parquet").exists():
                print("[merge] %s shard %d missing; skip" % (split, k), flush=True)
                continue
            m = json.loads((d / "manifest.json").read_text())
            parts.append(d / "h.bin")
            idxs.append(pd.read_parquet(d / "index.parquet"))
            ncharts += int(m.get("n_charts", 0))
        if not idxs:
            print("[merge] %s empty" % split, flush=True)
            continue
        sd = out / split
        sd.mkdir(parents=True, exist_ok=True)
        with open(sd / "h.bin", "wb") as fo:
            for p in parts:
                with open(p, "rb") as fi:
                    shutil.copyfileobj(fi, fo, 1 << 24)
        idx = pd.concat(idxs, ignore_index=True)
        bid = idx.beatmap_id.to_numpy()
        assert (pd.Series(bid).diff().dropna() >= 0).all(), "shard order breaks chart grouping"
        idx.to_parquet(sd / "index.parquet", index=False)
        meta = {"split": split, "n_charts": int(idx.beatmap_id.nunique()),
                "n_shards": len(idxs), "n_cores": int(len(idx)),
                "n_charts_expected": ncharts}
        (sd / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
        man["splits"][split] = meta
        print("[merge] %s charts=%d cores=%d shards=%d" %
              (split, meta["n_charts"], meta["n_cores"], len(idxs)), flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print("[merge] -> %s" % (out / "manifest.json"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
