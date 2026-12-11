#!/usr/bin/env python3
"""Strip a training checkpoint down to the metadata needed by the CPU readout.

fit_charthead_lp.py needs ck["cfg"], ck["args"] and ck["head"]; the encoder
weights (several hundred MB) are not needed to fit a fresh random-init ChartHead.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    for key in ("cfg", "head"):
        if key not in ck:
            raise SystemExit("checkpoint missing %r" % key)
    slim = {"cfg": ck["cfg"], "args": ck.get("args") or {},
            "head": ck["head"], "step": ck.get("step"),
            "pair_views": ck.get("pair_views")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, args.out)
    print("wrote %s (cfg/args/head, %.2f MB)"
          % (args.out, args.out.stat().st_size / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
