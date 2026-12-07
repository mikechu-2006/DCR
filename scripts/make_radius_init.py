#!/usr/bin/env python3
"""Create the shared random initialisation for the paired radius pretraining.

Both arms load this exact state dict (student, teacher and global vectors), so
the only difference between them is the upper-stack attention radius.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from dcr.full_chart_encoder import FullChartModel  # noqa: E402

ARMS = {
    "s512l": dict(dim=512, layers=8, heads=8, ff_mult=4, conv_hidden=256,
                  local_layers=4, global_tokens=32, global_feedback=False),
}


def state_hash(model) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sd[k].detach().float().cpu().numpy()).tobytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", default="s512l", choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--upper-window", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    pm = ARMS[args.arm]
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=args.dropout,
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=23000, local_layers=pm["local_layers"],
        window=128, upper_window=args.upper_window,
        global_tokens=pm["global_tokens"], global_feedback=pm["global_feedback"])
    h = state_hash(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "seed": int(args.seed),
                "upper_window": int(args.upper_window), "state_hash": h,
                "params": model.parameter_count()}, args.out)
    (args.out.parent / "init.json").write_text(json.dumps({
        "out": str(args.out), "seed": int(args.seed),
        "upper_window": int(args.upper_window), "state_hash": h,
        "params": model.parameter_count()}, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "state_hash": h}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
