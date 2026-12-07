#!/usr/bin/env python3
"""Dump per-window Lp scores s_w for one checkpoint/split.

s_w = w^T l2(h_w) + b, before the non-negativity clamp.  The later p sweep
aggregates max(s_w, 0)^p with the same note-count weights.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from step2_chart_encoder import (  # noqa: E402
    ChartHead, LpHead, _eval_frame, load_encoder, resolve_device, window_note_counts,
)
from d2v_main.charts import window_starts  # noqa: E402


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
        config=ck_args["config"], ckpt=str(args.checkpoint),
        init=ck_args.get("init", "d2v"), freeze="all", unfreeze_blocks=0,
        expand_channels=bool(ck_args.get("expand_channels", False)),
        split_table=args.split_table, split_col=args.split_col, osu_dir=args.osu_dir,
        frame_hz=int(ck_args.get("frame_hz", 100)),
        window_sec=float(ck_args.get("window_sec", 16.0)),
        sigma_ms=float(ck_args.get("sigma_ms", 8.0)),
        min_valid_sec=float(ck_args.get("min_valid_sec", 1.0)),
        max_windows=int(ck_args.get("max_windows", 24)),
        eval_batch_charts=int(args.eval_batch_charts), device=args.device)
    device = resolve_device(args.device)
    model, dim, spec, _ = load_encoder(ns, device)
    pool = ck_args.get("pool", "mean")
    if pool != "lp":
        raise SystemExit(f"checkpoint pool={pool}, not lp")
    head = LpHead(dim, power=float(ck_args.get("lp_power", 8.0)),
                  eps=float(ck_args.get("lp_eps", 0.0)))
    head.load_state_dict(ck["head"], strict=True)
    model.to(device).eval(); head.to(device).eval()

    test, val, cache = _eval_frame(ns, spec)
    frame = test if args.split == "test" else val
    chart_ids = sorted(frame.beatmap_id.unique().tolist())
    ss, ps, ptr = [], [], [0]
    with torch.inference_mode():
        for k in range(0, len(chart_ids), ns.eval_batch_charts):
            chunk = chart_ids[k:k + ns.eval_batch_charts]
            xs, valid, wc, wn = [], [], [], []
            for c in chunk:
                events, n_frames = cache.get(c)
                starts = window_starts(n_frames, cache.window_frames)
                if ns.max_windows > 0:
                    starts = starts[:ns.max_windows]
                if not starts:
                    starts = [0]
                x, v = cache.build(c, starts)
                xs.append(x); valid.append(v)
                wc.extend([len(xs) - 1] * len(starts))
                wn.append(window_note_counts(events, starts, cache.window_frames))
            x = torch.from_numpy(np.concatenate(xs)).to(device)
            v = torch.from_numpy(np.concatenate(valid)).to(device)
            wc = torch.tensor(wc, dtype=torch.long, device=device)
            wt = torch.from_numpy(np.concatenate(wn)).to(device).float()
            t_out = (x.size(2) + 1) // 2
            vo = (v + 1) // 2
            vm = torch.arange(t_out, device=device)[None, :] < vo[:, None]
            f, _ = model.forward_student(x, vm, None)
            f = torch.nan_to_num(f.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            w = vm.float().unsqueeze(-1)
            wv = (f * w).sum(1) / w.sum(1).clamp_min(1.0)
            u = torch.nn.functional.normalize(wv.float(), dim=-1)
            s = u @ head.w + head.b
            ss.append(s.cpu().numpy().astype(np.float32))
            ps.append(wt.cpu().numpy().astype(np.float32))
            for cid, n in zip(chunk, [len(z) for z in wn]):
                ptr.append(ptr[-1] + n)
            if (k // ns.eval_batch_charts) % 50 == 0:
                print(f"[dump-s] {k+len(chunk)}/{len(chart_ids)} windows={ptr[-1]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, s=np.concatenate(ss), p=np.concatenate(ps),
                        ptr=np.asarray(ptr, dtype=np.int64),
                        chart_ids=np.asarray(chart_ids, dtype=np.int64))
    print(f"[dump-s] wrote {args.out} charts={len(chart_ids)} windows={ptr[-1]}", flush=True)


if __name__ == "__main__":
    main()