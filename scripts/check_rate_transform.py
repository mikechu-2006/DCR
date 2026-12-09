#!/usr/bin/env python3
"""Assert dcr.rate_transform.at_rate matches the deployed MMA service byte for byte.

The A6000 box runs python 3.10, where deploy/mma/cpu_service.py cannot even be
imported (hashlib.file_digest), so the pretraining data path carries its own copy
of the transform.  This script proves the copy is faithful wherever the service
is importable (run it on the development machine, not on the A6000 box).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dcr.rate_transform import at_rate as local_at_rate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--charts", type=int, default=40)
    ap.add_argument("--rates", default="0.9,0.95,1.05,1.1")
    args = ap.parse_args()

    from deploy.mma.cpu_service import at_rate as service_at_rate

    fit = pd.read_parquet(args.manifest).query("pretrain_split == 'fit'")
    ids = sorted(int(x) for x in fit.beatmap_id.unique())[: args.charts]
    rates = [float(x) for x in args.rates.split(",")]
    bad = 0
    for bid in ids:
        raw = (ROOT / "data/osu_cache" / f"{bid}.osu").read_bytes()
        for rate in rates:
            if local_at_rate(raw, rate)[0] != service_at_rate(raw, rate)[0]:
                bad += 1
                print(f"[rate-transform] MISMATCH beatmap_id={bid} rate={rate}")
    print(f"[rate-transform] charts={len(ids)} rates={rates} "
          f"comparisons={len(ids) * len(rates)} mismatches={bad}")
    print("[rate-transform] " + ("PASS" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
