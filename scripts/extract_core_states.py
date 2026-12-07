#!/usr/bin/env python3
"""extract_core_states -- short-view 30-token core cache for the local-difficulty/stamina probe.

For every chart, cut the 50 Hz token grid into non-overlapping 30-token cores
(0.6 s).  Each core is encoded by a *separate* forward pass on a 54-token block
(30 core + 12 left/right halo = 108 frames at 100 Hz), so the local head cannot
see the 16 s window context.  For every core with judgement mass n_i > 0 we
store

  h_i        judgement-weighted pooled 512-d core representation (float16)
  n_i        judgement mass in the core (tap 1.0, LN head/tail 0.5 each)
  t_ms       core start time
  n_obj      object onsets inside the core (for the fixed load proxy u)
  hold_frac  fraction of the core's frames with any column held (for u)

Outputs per split: h.bin, index.parquet, manifest.json.

Example:
  python scripts/extract_core_states.py --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
    --split-table data/processed/step1_h4c_s1.parquet --splits train,val,test \
    --out-dir data/processed/h4c_a20d_core_states --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

import step2_chart_encoder as sce  # noqa: E402
from d2v_main.attributes import build_attribute_window, parse_attributes  # noqa: E402
from d2v_main.charts import build_roll  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="data2vec_main/configs/audio_style_a20_b.yaml")
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--core-tokens", type=int, default=30)
    ap.add_argument("--halo-tokens", type=int, default=12)
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--sigma-ms", type=float, default=8.0)
    ap.add_argument("--max-train-frames", type=int, default=0,
                    help="0 = no length filter (local pipeline is linear in chart length)")
    ap.add_argument("--batch-blocks", type=int, default=1024)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def _token_mass(events, n_tokens: int) -> np.ndarray:
    p = np.zeros(n_tokens, np.float32)
    for e in events:
        t = int(e.t) // 2
        if 0 <= t < n_tokens:
            p[t] += 0.5 if e.end is not None else 1.0
        if e.end is not None:
            q = int(e.end) // 2
            if 0 <= q < n_tokens:
                p[q] += 0.5
    return p


def _hold_mask(events, n_frames: int) -> np.ndarray:
    diff = np.zeros(n_frames + 1, np.int32)
    for e in events:
        if e.end is None:
            continue
        a = max(0, int(e.t))
        b = min(n_frames, int(e.end))
        if b > a:
            diff[a] += 1
            diff[b] -= 1
    return np.cumsum(diff[:n_frames]) > 0


def write_split(model, spec, df, split, out_dir: Path, args, device):
    dtype = np.float16 if args.dtype == "fp16" else np.float32
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    store = sce.ChartStore(args.osu_dir, ids=sorted(df.beatmap_id.unique().tolist()))
    ids = sorted(df[df[args.split_col] == split].beatmap_id.unique().tolist())
    ids = [c for c in ids if int(c) in set(store.ids)]
    n_all = len(ids)
    if int(args.num_shards) > 1:
        k, N = int(args.shard), int(args.num_shards)
        ids = ids[k * n_all // N:(k + 1) * n_all // N]
    if args.limit_charts:
        ids = ids[: args.limit_charts]
    if not ids:
        print("[core] split=%s empty" % split, flush=True)
        return None

    core = int(args.core_tokens)
    halo = int(args.halo_tokens)
    win_tokens = core + 2 * halo
    win_frames = 2 * win_tokens
    n_channels = int(spec.n_channels)
    cols = {k: [] for k in ("beatmap_id", "core_idx", "tok_start", "n",
                            "t_ms", "n_obj", "hold_frac", "n_valid")}
    n_positions = 0
    t0 = time.time()
    h_path = split_dir / "h.bin"
    with open(h_path, "wb") as fh:
        for ci, cid in enumerate(ids):
            events, n_frames = sce.parse_chart(str(store.path(int(cid))), args.frame_hz)
            if n_frames <= 0 or not events:
                continue
            if args.max_train_frames and split == "train" and n_frames > args.max_train_frames:
                continue
            roll = build_roll(events, n_frames, args.frame_hz, args.sigma_ms)
            try:
                attrs = parse_attributes(str(store.path(int(cid))), args.frame_hz)
                attr = build_attribute_window(attrs, 0, n_frames, args.frame_hz,
                                              spec, args.sigma_ms)
            except Exception:
                attr = np.zeros((n_channels - 8, n_frames), np.float32)
            x = np.concatenate([roll, attr], axis=0).astype(np.float32, copy=False)
            if x.shape[0] != n_channels:
                print("[core] chart %d channels %d != %d; skip" %
                      (cid, x.shape[0], n_channels), flush=True)
                continue
            n_tok = (n_frames + 1) // 2
            n_cores = (n_tok + core - 1) // core
            p_tok = _token_mass(events, n_tok)
            hold = _hold_mask(events, n_frames)
            ev_t = np.fromiter((int(e.t) for e in events), np.int64, len(events))
            ci_arr = np.arange(n_cores, dtype=np.int64)
            f0s = 60 * ci_arr
            f1s = np.minimum(f0s + 60, n_frames)
            n_obj_arr = (np.searchsorted(ev_t, f1s, side="left")
                         - np.searchsorted(ev_t, f0s, side="left"))

            starts = np.maximum(0, 2 * (core * ci_arr - halo))
            xb = np.zeros((n_cores, n_channels, win_frames), np.float32)
            valid = np.zeros(n_cores, np.int64)
            for i, s in enumerate(starts):
                seg = x[:, s:s + win_frames]
                xb[i, :, :seg.shape[1]] = seg
                valid[i] = seg.shape[1]

            for b0 in range(0, n_cores, args.batch_blocks):
                b1 = min(n_cores, b0 + args.batch_blocks)
                xt = torch.from_numpy(xb[b0:b1]).to(device)
                vo = (valid[b0:b1] + 1) // 2
                vm = torch.arange(win_tokens, device=device)[None, :] < torch.from_numpy(
                    vo).to(device)[:, None]
                out, _ = model.forward_student(xt, vm, None)
                out = torch.nan_to_num(out.float(), nan=0.0, posinf=1e4,
                                       neginf=-1e4).cpu().numpy()
                for i in range(b0, b1):
                    gi = core * i
                    s0 = int(starts[i])
                    w0 = gi - s0 // 2
                    hi = min(core, n_tok - gi)
                    if hi <= 0:
                        continue
                    w_idx = np.arange(w0, w0 + hi)
                    ok = (w_idx >= 0) & (w_idx < win_tokens)
                    if not ok.any():
                        continue
                    t_idx = gi + np.flatnonzero(ok)
                    ww = w_idx[ok]
                    pp = p_tok[t_idx]
                    pos = pp > 0
                    if not pos.any():
                        continue
                    pv = pp[pos]
                    hv = out[i - b0, ww[pos], :]
                    n_i = float(pv.sum())
                    h_i = (hv * pv[:, None]).sum(axis=0) / n_i
                    h_i.astype(dtype).tofile(fh)
                    f0 = int(f0s[i])
                    f1 = int(f1s[i])
                    cols["beatmap_id"].append(np.int64(cid))
                    cols["core_idx"].append(np.int32(i))
                    cols["tok_start"].append(np.int32(gi))
                    cols["n"].append(np.float32(n_i))
                    cols["t_ms"].append(np.float32(f0 * 1000.0 / args.frame_hz))
                    cols["n_obj"].append(np.int16(min(int(n_obj_arr[i]), 32767)))
                    cols["hold_frac"].append(
                        np.float32(hold[f0:f1].mean()) if f1 > f0 else np.float32(0.0))
                    cols["n_valid"].append(np.int16(hi))
                    n_positions += 1
            if args.log_every and ((ci + 1) % args.log_every == 0 or ci + 1 == len(ids)):
                rate = (ci + 1) / max(1e-9, time.time() - t0)
                print("[core] %s %d/%d charts %.1f charts/s cores=%d" %
                      (split, ci + 1, len(ids), rate, n_positions), flush=True)

    index = pd.DataFrame({
        "beatmap_id": np.asarray(cols["beatmap_id"], np.int64),
        "core_idx": np.asarray(cols["core_idx"], np.int32),
        "tok_start": np.asarray(cols["tok_start"], np.int32),
        "n": np.asarray(cols["n"], np.float32),
        "t_ms": np.asarray(cols["t_ms"], np.float32),
        "n_obj": np.asarray(cols["n_obj"], np.int16),
        "hold_frac": np.asarray(cols["hold_frac"], np.float32),
        "n_valid": np.asarray(cols["n_valid"], np.int16),
    })
    index.to_parquet(split_dir / "index.parquet", index=False)
    meta = {"split": split, "n_charts": len(ids), "n_charts_all": n_all,
            "shard": int(args.shard), "num_shards": int(args.num_shards),
            "n_cores": int(n_positions),
            "core_tokens": core, "halo_tokens": halo, "win_frames": win_frames,
            "dtype": args.dtype, "frame_hz": args.frame_hz,
            "elapsed_sec": round(time.time() - t0, 1)}
    (split_dir / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("[core] %s done %s" % (split, json.dumps(meta)), flush=True)
    return meta


def main(argv=None) -> int:
    args = parse_args(argv)
    sce.set_deterministic(0)
    device = sce.resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_args = type("A", (), {})()
    enc_args.config = args.config
    enc_args.ckpt = args.ckpt
    enc_args.window_sec = 16.0
    enc_args.frame_hz = args.frame_hz
    enc_args.sigma_ms = args.sigma_ms
    enc_args.init = "d2v"
    enc_args.freeze = "all"
    enc_args.unfreeze_blocks = 0
    enc_args.expand_channels = False
    enc_args.min_valid_sec = 1.0
    enc_args.device = args.device
    model, dim, spec, cfg = sce.load_encoder(enc_args, device)
    model.eval()
    df = pd.read_parquet(args.split_table)
    manifest = {"checkpoint": str(args.ckpt),
                "checkpoint_sha256": sce.sha256_file(Path(args.ckpt)),
                "config": str(args.config), "dim": int(dim),
                "n_channels": int(spec.n_channels),
                "core_tokens": args.core_tokens, "halo_tokens": args.halo_tokens,
                "frame_hz": args.frame_hz, "sigma_ms": args.sigma_ms,
                "dtype": args.dtype, "splits": {},
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "git_rev": sce.git_rev(ROOT)}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        meta = write_split(model, spec, df, split, out_dir, args, device)
        if meta:
            manifest["splits"][split] = meta
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("[core] manifest -> %s" % (out_dir / "manifest.json"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
