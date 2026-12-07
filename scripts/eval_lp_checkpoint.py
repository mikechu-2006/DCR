#!/usr/bin/env python3
"""Encode one split with an explicit D/Lp checkpoint (no training, no test NLL)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from step2_chart_encoder import (  # noqa: E402
    ChartHead, LpHead, _eval_frame, encode_charts, load_encoder, resolve_device,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-batch-charts", type=int, default=8)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ck_args = ck.get("args") or {}
    ns = argparse.Namespace(
        config=ck_args["config"],
        ckpt=str(args.checkpoint),
        init=ck_args.get("init", "d2v"),
        freeze="all",
        unfreeze_blocks=0,
        expand_channels=bool(ck_args.get("expand_channels", False)),
        split_table=args.split_table,
        split_col=args.split_col,
        osu_dir=args.osu_dir,
        frame_hz=int(ck_args.get("frame_hz", 100)),
        window_sec=float(ck_args.get("window_sec", 16.0)),
        sigma_ms=float(ck_args.get("sigma_ms", 8.0)),
        min_valid_sec=float(ck_args.get("min_valid_sec", 1.0)),
        max_windows=int(ck_args.get("max_windows", 24)),
        eval_batch_charts=int(args.eval_batch_charts),
        device=args.device,
    )
    device = resolve_device(args.device)
    model, dim, spec, _ = load_encoder(ns, device)
    pool = ck_args.get("pool", "mean")
    if pool == "lp":
        head = LpHead(dim, power=float(ck_args.get("lp_power", 8.0)),
                      eps=float(ck_args.get("lp_eps", 0.0)))
    else:
        head = ChartHead(dim, int(ck_args.get("hid", 256)),
                         float(ck_args.get("dropout", 0.1)))
    head.load_state_dict(ck["head"], strict=True)
    model.to(device).eval()
    head.to(device).eval()

    test, val, cache = _eval_frame(ns, spec)
    frame = test if args.split == "test" else val
    chart_ids = sorted(frame.beatmap_id.unique().tolist())
    d = encode_charts(model, head, cache, chart_ids, ns, device,
                      batch_charts=ns.eval_batch_charts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"beatmap_id": list(d.keys()), "d": list(d.values())}).to_parquet(
        args.out, index=False)
    print(f"[eval-lp] {args.split}: {len(d)} charts -> {args.out}", flush=True)


if __name__ == "__main__":
    main()