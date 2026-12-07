#!/usr/bin/env python3
"""extract_token_states -- per-token a20d states for the threshold-pooling Stage A.

Runs the frozen a20d encoder over **every** 16 s window of every chart in the
requested splits (train is filtered to n_frames <= 38400), and stores only the
tokens that carry judgement mass:

  train / val / test
    h.bin        flat float16 [N_tokens, 512]
    index.parquet beatmap_id, window_idx, token_idx, p_i, offset
    manifest.json

Judgement mass follows the stable convention: a tap contributes 1.0 at its
onset token; a hold note contributes 0.5 at the head token and 0.5 at the tail
token (possibly in different windows).  p_i = 0 tokens are *not stored*: they
have zero weight in the threshold equation and their context is already baked
into the stored tokens' hidden states by the encoder's attention.

Example (HPC, GPU):
    python scripts/extract_token_states.py \
      --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
      --config data2vec_main/configs/audio_style_a20_b.yaml \
      --split-table data/processed/step1_h4c_s1.parquet \
      --splits train,val,test --out-dir data/processed/h4c_a20d_token_states \
      --dtype fp16 --device cuda --batch-charts 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

import step2_chart_encoder as sce  # noqa: E402
from d2v_main.charts import window_starts  # noqa: E402

MAX_TOKENS = 800  # 16 s * 100 Hz -> 1600 frames -> 50 Hz -> 800 tokens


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
    ap.add_argument("--window-sec", type=float, default=16.0)
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--sigma-ms", type=float, default=8.0)
    ap.add_argument("--min-valid-sec", type=float, default=1.0)
    ap.add_argument("--max-train-frames", type=int, default=38400)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--batch-charts", type=int, default=8)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def _token_mass(events, n_windows: int, window_frames: int):
    """Stable p_i: tap 1.0 at onset; hold 0.5 at head and 0.5 at tail."""
    flat = np.zeros(n_windows * MAX_TOKENS, np.float32)
    for e in events:
        head = int(e.t)
        tail = int(e.end) if e.end is not None else None
        w = min(max(head // window_frames, 0), n_windows - 1)
        f = min(max((head - w * window_frames) // 2, 0), MAX_TOKENS - 1)
        flat[w * MAX_TOKENS + f] += 1.0 if tail is None else 0.5
        if tail is not None:
            w2 = min(max(tail // window_frames, 0), n_windows - 1)
            f2 = min(max((tail - w2 * window_frames) // 2, 0), MAX_TOKENS - 1)
            flat[w2 * MAX_TOKENS + f2] += 0.5
    return flat


def _write_split(model, cache, ids, split: str, out_dir: Path, args, device,
                 n_events_qc: list):
    dtype = np.float16 if args.dtype == "fp16" else np.float32
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    h_path = split_dir / "h.bin"
    index_rows = {"beatmap_id": [], "window_idx": [], "token_idx": [],
                  "p_i": [], "offset": []}
    n_positions = 0
    n_events = 0
    n_windows = 0
    p_mass = 0.0
    t0 = time.time()
    with open(h_path, "wb") as fh:
        for start in range(0, len(ids), args.batch_charts):
            chunk = ids[start:start + args.batch_charts]
            xs, valid, spans = [], [], []
            for cid in chunk:
                events, nf = cache.get(cid)
                if split == "train" and nf > args.max_train_frames:
                    continue
                starts = window_starts(nf, cache.window_frames)
                if not starts:
                    starts = [0]
                x, v = cache.build(cid, starts)
                xs.append(x)
                valid.append(v)
                spans.append((cid, events, nf, len(starts), np.asarray(v)))
            if not xs:
                continue
            x = torch.from_numpy(np.concatenate(xs)).to(device)
            v = torch.from_numpy(np.concatenate(valid)).to(device)
            t_out = (x.size(2) + 1) // 2
            vo = (v + 1) // 2
            vm = torch.arange(t_out, device=device)[None, :] < vo[:, None]
            out, _ = model.forward_student(x, vm, None)
            out = torch.nan_to_num(out.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            out_np = out.cpu().numpy()
            off = 0
            for cid, events, nf, nw, vv in spans:
                token_mass = _token_mass(events, nw, cache.window_frames)
                positions = np.flatnonzero(token_mass > 0)
                if positions.size:
                    w_idx = positions // MAX_TOKENS
                    f_idx = positions % MAX_TOKENS
                    vo_w = ((vv + 1) // 2)[w_idx]
                    keep = f_idx < vo_w
                    if not keep.all():
                        n_events_qc.append((int(cid), "token_outside_valid"))
                        positions = positions[keep]
                        w_idx = w_idx[keep]
                        f_idx = f_idx[keep]
                    p = token_mass[positions]
                    h = out_np[off + w_idx, f_idx]
                    h.astype(dtype).tofile(fh)
                    m = int(len(positions))
                    index_rows["beatmap_id"].append(np.full(m, int(cid), np.int64))
                    index_rows["window_idx"].append(w_idx.astype(np.int16))
                    index_rows["token_idx"].append(f_idx.astype(np.int16))
                    index_rows["p_i"].append(p.astype(np.float32))
                    index_rows["offset"].append(
                        np.arange(n_positions, n_positions + m, dtype=np.int64))
                    n_positions += m
                    p_mass += float(p.sum())
                n_events += len(events)
                n_windows += nw
                # stable-convention QC: sum(p) == number of objects
                if abs(float(token_mass.sum()) - float(len(events))) > 1e-6:
                    n_events_qc.append((int(cid), "p_sum_mismatch"))
                off += nw
            done = start + len(chunk)
            if args.log_every and (done % args.log_every == 0 or done == len(ids)):
                rate = done / max(1e-9, time.time() - t0)
                print("[extract] %s %d/%d charts %.1f charts/s tokens=%d"
                      % (split, done, len(ids), rate, n_positions), flush=True)
    index = pd.DataFrame({
        "beatmap_id": np.concatenate(index_rows["beatmap_id"]) if index_rows["beatmap_id"] else np.zeros(0, np.int64),
        "window_idx": np.concatenate(index_rows["window_idx"]) if index_rows["window_idx"] else np.zeros(0, np.int16),
        "token_idx": np.concatenate(index_rows["token_idx"]) if index_rows["token_idx"] else np.zeros(0, np.int16),
        "p_i": np.concatenate(index_rows["p_i"]) if index_rows["p_i"] else np.zeros(0, np.float32),
        "offset": np.concatenate(index_rows["offset"]) if index_rows["offset"] else np.zeros(0, np.int64),
    })
    index.to_parquet(split_dir / "index.parquet", index=False)
    meta = {
        "split": split, "n_charts": int(len(ids)), "n_windows": int(n_windows),
        "n_positions": int(n_positions), "n_events": int(n_events),
        "p_mass": float(p_mass), "dtype": args.dtype,
        "h_bytes": int(n_positions * 512 * np.dtype(dtype).itemsize),
        "index_rows": int(len(index)), "elapsed_sec": round(time.time() - t0, 1),
    }
    (split_dir / "manifest.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print("[extract] %s done %s" % (split, json.dumps(meta)), flush=True)
    return meta


def main(argv=None) -> int:
    args = parse_args(argv)
    sce.set_deterministic(0)
    device = sce.resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_args = SimpleNamespace(
        config=args.config, ckpt=args.ckpt, window_sec=args.window_sec,
        frame_hz=args.frame_hz, sigma_ms=args.sigma_ms, init="d2v",
        freeze="all", unfreeze_blocks=0, expand_channels=False,
        min_valid_sec=args.min_valid_sec, device=args.device,
    )
    model, dim, spec, cfg = sce.load_encoder(enc_args, device)
    model.eval()
    window_frames = int(round(args.window_sec * args.frame_hz))

    df = pd.read_parquet(args.split_table)
    store = sce.ChartStore(args.osu_dir, ids=sorted(df.beatmap_id.unique().tolist()))
    df = df[df.beatmap_id.isin(set(store.ids))].copy()
    cache = sce.ChartCache(store, args.frame_hz, window_frames, args.sigma_ms,
                           int(round(args.min_valid_sec * args.frame_hz)), spec=spec)

    manifest = {
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": sce.sha256_file(Path(args.ckpt)),
        "config": str(args.config), "dim": int(dim),
        "n_channels": int(spec.n_channels), "window_sec": float(args.window_sec),
        "frame_hz": int(args.frame_hz), "sigma_ms": float(args.sigma_ms),
        "max_train_frames": int(args.max_train_frames), "max_windows": 0,
        "dtype": args.dtype, "splits": {},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_rev": sce.git_rev(ROOT),
    }
    qc: list = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        ids = sorted(df[df[args.split_col] == split].beatmap_id.unique().tolist())
        if split == "train":
            ids = [c for c in ids if cache.get(c)[1] <= args.max_train_frames]
        if args.limit_charts:
            ids = ids[: args.limit_charts]
        if not ids:
            print("[extract] split=%s empty; skipped" % split, flush=True)
            continue
        print("[extract] split=%s charts=%d" % (split, len(ids)), flush=True)
        meta = _write_split(model, cache, ids, split, out_dir, args, device, qc)
        manifest["splits"][split] = meta
    manifest["qc_issues"] = qc[:100]
    manifest["n_qc_issues"] = len(qc)
    overall = out_dir / "manifest.json"
    if overall.exists():
        try:
            old = json.loads(overall.read_text())
            merged = dict(old.get("splits", {}))
            merged.update(manifest["splits"])
            manifest["splits"] = merged
        except Exception:
            pass
    overall.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(manifest["splits"], indent=1), flush=True)
    print("[extract] done; qc issues=%d" % len(qc), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
