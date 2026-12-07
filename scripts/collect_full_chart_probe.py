#!/usr/bin/env python3
"""Collect full-chart linear-probe metrics into one table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rows = []
    for p in sorted(args.root.rglob("metrics.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        rel = p.parent.relative_to(args.root)
        test = d.get("test", {})
        best = d.get("best", {})
        val = best.get("val", {})
        rows.append({
            "arm": str(rel).split("/")[0],
            "head_mode": str(rel),
            "test_record": test.get("record"),
            "test_pair": test.get("pair"),
            "test_macro": test.get("macro"),
            "val_record": val.get("record"),
            "beta": test.get("beta"),
            "lam": best.get("lam"),
            "n_test": test.get("n"),
        })
    df = pd.DataFrame(rows).sort_values(["arm", "head_mode"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
