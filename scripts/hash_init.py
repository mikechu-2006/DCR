#!/usr/bin/env python3
"""Hash the seed-0 initial state of the a20d-style encoder.

Gate S1 of the 60 s plan: seed_all(0) followed by Data2VecModel(cfg) must give
the same sha256 for the 16 s and 60 s configs, because data.window_sec does not
enter model construction (sinusoidal PE is a fixed buffer, not a parameter).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data2vec_main"))

from d2v_main.config import load_config  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from d2v_main.utils import seed_all  # noqa: E402


def state_sha256(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    seed_all(seed)
    model = Data2VecModel(cfg)
    info = {
        "config": str(args.config),
        "seed": seed,
        "window_sec": float(cfg["data"]["window_sec"]),
        "in_channels": int(cfg["model"]["in_channels"]),
        "dim": int(cfg["model"]["dim"]),
        "layers": int(cfg["model"]["layers"]),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "init_sha256": state_sha256(model.state_dict()),
    }
    print(json.dumps(info, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(info, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
