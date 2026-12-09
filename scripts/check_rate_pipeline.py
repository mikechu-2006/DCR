#!/usr/bin/env python3
"""Data-path acceptance checks for the L512 rate plan (CPU only).

1. every 1.0x plan row rebuilds exactly the same tensor as the historical
   original-speed path (bit-identical 20-channel roll and n_tokens);
2. every rated row's valid token count matches the plan's n_tokens (or differs
   by at most one token when the scaled end frame had to be clamped);
3. no row exceeds the model's token capacity (--max-frames).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from dcr.full_chart_data import build_roll  # noqa: E402
from step2_chart_encoder import ChartCache  # noqa: E402

import pretrain_full_chart_radius as P  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path,
                    default=ROOT / "data/processed/full_chart_rate_segments.parquet")
    ap.add_argument("--base", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--rate-osu-dir", type=Path, default=ROOT / "data/osu_rate")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--max-frames", type=int, default=24000)
    ap.add_argument("--charts", type=int, default=8,
                    help="use the N lowest beatmap_ids (matches --limit-charts)")
    ap.add_argument("--pick", choices=("lowest", "longest"), default="lowest",
                    help="lowest: N smallest ids; longest: N charts with the "
                         "longest planned segments (exercises the token capacity)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])

    plan = pd.read_parquet(args.plan)
    base = pd.read_parquet(args.base)
    if args.pick == "longest":
        order = (plan.groupby("beatmap_id").n_tokens.max()
                 .sort_values(ascending=False))
        keep = set(int(x) for x in order.index[: args.charts])
    else:
        keep = set(sorted(int(x) for x in plan.beatmap_id.unique())[: args.charts])
    plan = plan[plan.beatmap_id.isin(keep)].reset_index(drop=True)
    base = base[base.beatmap_id.isin(keep)].reset_index(drop=True)

    ds = P.SegDataset(plan, spec, frame_hz, sigma_ms,
                      rate_osu_dir=args.rate_osu_dir, max_entries=0)
    ref_store = ChartStore(ROOT / "data/osu_cache", ids=sorted(keep))
    ref = ChartCache(ref_store, frame_hz, 800, sigma_ms, 100, spec=spec)

    ident_bad = 0
    clamped = 0
    tok_bad = []
    max_tok = 0
    rows = []
    for i in range(len(ds)):
        item = ds[i]
        r = plan.iloc[i]
        bid, rate = int(r.beatmap_id), int(r.rate_pct)
        x = item["x"].numpy()
        max_tok = max(max_tok, int(item["valid_len"]))
        if rate == 100:
            y = build_roll(ref, bid, int(r.start_frame), int(r.end_frame))
            same = (y is not None and y.shape == x.shape
                    and np.array_equal(x, y)
                    and int(item["valid_len"]) == int(r.n_tokens))
            if not same:
                ident_bad += 1
                rows.append((bid, rate, "IDENTITY_MISMATCH",
                             None if y is None else y.shape, x.shape,
                             int(item["valid_len"]), int(r.n_tokens)))
        else:
            d = int(item["valid_len"]) - int(r.n_tokens)
            if d == -1:
                clamped += 1
            elif d != 0:
                tok_bad.append((bid, rate, int(item["valid_len"]), int(r.n_tokens), d))
    print(f"[check] rows={len(plan)} charts={len(keep)} "
          f"rates={plan.rate_pct.value_counts().sort_index().to_dict()}")
    print(f"[check] identical_1.0x={'PASS' if ident_bad == 0 else f'FAIL({ident_bad})'} "
          f"max_valid_tokens={max_tok} capacity={args.max_frames}")
    if ident_bad:
        for row in rows[:10]:
            print("[check] IDENTITY", row)
    print(f"[check] clamped_rows={clamped} (scaled end frame beyond the "
          f"transformed chart, costs exactly 1 token)")
    if tok_bad:
        print(f"[check] token mismatches vs plan: {len(tok_bad)}")
        for row in tok_bad[:10]:
            print("[check] TOK", row)
    else:
        print("[check] token counts match the plan exactly")
    ok = (ident_bad == 0) and (max_tok <= args.max_frames) and (len(tok_bad) == 0)
    print(f"[check] {'PASS' if ok else 'CHECK'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
