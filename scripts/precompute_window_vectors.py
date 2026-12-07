#!/usr/bin/env python3
"""precompute_window_vectors -- Stage 0 of the hierarchical (plan B) experiment.

Runs the frozen a20d window encoder over every 16 s window of every chart in the
H4c split and stores one 512-d vector per (chart, window).  Stage 1 (the B0
pilot) then trains only the level-2 cross-window Transformer on these vectors.

The window protocol is the evaluation protocol of the mean-pooled arms:
window_starts(n_frames, 16 s)[:max_windows], valid frames per window, window
vector = valid-frame mean of the level-1 output (see
scripts/step2_chart_encoder.py::encode_charts).  Doing it once here keeps B0
cheap and makes the frozen-level-1 baseline reproducible.

Example (HPC, A800):
    python scripts/precompute_window_vectors.py \
        --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
        --config data2vec_main/configs/audio_style_a20_b.yaml \
        --split-table data/processed/step1_h4c_s1.parquet \
        --out-dir data/processed/h4c_a20d_window_vectors --splits train,val,test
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
from d2v_main.checkpoint import load_model_state_expanded  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from d2v_main.window_cache import write_window_vectors  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="frozen level-1 checkpoint")
    ap.add_argument("--init-backbone", default=None,
                    help="strict conv/student-only backbone (objective ablation)")
    ap.add_argument("--config", default="data2vec_main/configs/audio_style_a20_b.yaml")
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--window-sec", type=float, default=16.0)
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--sigma-ms", type=float, default=8.0)
    ap.add_argument("--min-valid-sec", type=float, default=1.0)
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--batch-charts", type=int, default=16)
    ap.add_argument("--limit-charts", type=int, default=0,
                    help="only the first N charts of each split (smoke tests)")
    ap.add_argument("--log-every", type=int, default=400)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


@torch.inference_mode()
def encode_split(model, cache, ids, dim: int, max_windows: int, window_frames: int,
                 batch_charts: int, log_every: int, device, tag: str):
    n_all = len(ids)
    h = np.zeros((n_all, max_windows, dim), np.float32)
    wvalid = np.zeros((n_all, max_windows), bool)
    n_windows = np.zeros(n_all, np.int16)
    n_windows_all = np.zeros(n_all, np.int16)
    n_frames = np.zeros(n_all, np.int32)
    frames_used = np.zeros(n_all, np.int32)
    t0 = time.time()
    for start in range(0, n_all, batch_charts):
        chunk = ids[start:start + batch_charts]
        xs, valid, spans = [], [], []
        for c in chunk:
            _, nf = cache.get(c)
            starts_all = sce.window_starts(nf, window_frames)
            starts = starts_all[:max_windows]
            if not starts:
                starts = [0]
            x, v = cache.build(c, starts)
            xs.append(x)
            valid.append(v)
            spans.append((len(starts), len(starts_all), int(nf), np.asarray(v)))
        x = torch.from_numpy(np.concatenate(xs, 0)).to(device)
        v = torch.from_numpy(np.concatenate(valid, 0)).to(device)
        t_out = (x.size(2) + 1) // 2
        vo = (v + 1) // 2
        vm = torch.arange(t_out, device=x.device)[None, :] < vo[:, None]
        out, _ = model.forward_student(x, vm, None)
        out = torch.nan_to_num(out.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        w = vm.float().unsqueeze(-1)
        win_vec = ((out * w).sum(1) / w.sum(1).clamp_min(1.0)).cpu().numpy()
        off = 0
        for i, (n, n_all_w, nf, vv) in enumerate(spans):
            h[start + i, :n] = win_vec[off:off + n]
            wvalid[start + i, :n] = ((vv + 1) // 2) > 0
            n_windows[start + i] = int(n)
            n_windows_all[start + i] = int(min(n_all_w, 32767))
            n_frames[start + i] = nf
            frames_used[start + i] = int(vv.sum())
            off += n
        done = start + len(chunk)
        if log_every and (done % log_every == 0 or done == n_all):
            rate = done / max(1e-9, time.time() - t0)
            eta = (n_all - done) / max(1e-9, rate)
            print("[precompute] %s %d/%d charts (%.1f charts/s, eta %.0f min)"
                  % (tag, done, n_all, rate, eta / 60.0), flush=True)
    return h, wvalid, n_windows, n_windows_all, n_frames, frames_used


def main(argv=None) -> int:
    args = parse_args(argv)
    sce.set_deterministic(0)
    device = sce.resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    src = args.init_backbone or args.ckpt
    if not src:
        raise SystemExit("pass --ckpt or --init-backbone")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    cfg = sce.resolve_cfg(args, ckpt)
    spec = sce.ChannelSpec.from_config(cfg)
    dim = int(cfg["model"]["dim"])
    window_frames = int(round(args.window_sec * args.frame_hz))
    model = Data2VecModel(cfg, with_teacher=not bool(args.init_backbone))
    if args.init_backbone:
        from d2v_main.checkpoint import load_backbone_strict
        info = load_backbone_strict(model, ckpt, with_mask_emb=False)
    else:
        info = load_model_state_expanded(model, ckpt, expand=False)
    model.to(device).eval()
    print("[precompute] ckpt=%s step=%s dim=%d channels=%d windows=%d"
          % (src, ckpt.get("step"), dim, spec.n_channels, args.max_windows),
          flush=True)

    df = pd.read_parquet(args.split_table)
    if args.split_col not in df.columns:
        raise SystemExit("%s: no %s column" % (args.split_table, args.split_col))
    store = sce.ChartStore(args.osu_dir, ids=sorted(df.beatmap_id.unique().tolist()))
    df = df[df.beatmap_id.isin(set(store.ids))].copy()
    cache = sce.ChartCache(store, args.frame_hz, window_frames, args.sigma_ms,
                           int(round(args.min_valid_sec * args.frame_hz)), spec=spec)

    manifest = {
        "checkpoint": str(src),
        "checkpoint_sha256": sce.sha256_file(Path(src)),
        "checkpoint_step": ckpt.get("step"),
        "config": str(args.config),
        "config_sha256": sce.config_sha256(args.config),
        "dim": dim,
        "n_channels": int(spec.n_channels),
        "window_sec": float(args.window_sec),
        "frame_hz": int(args.frame_hz),
        "max_windows": int(args.max_windows),
        "expand": info,
        "splits": {},
        "git_rev": sce.git_rev(ROOT),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        ids = sorted(df[df[args.split_col] == split].beatmap_id.unique().tolist())
        if args.limit_charts:
            ids = ids[:args.limit_charts]
        if not ids:
            print("[precompute] split=%s has no charts; skipped" % split, flush=True)
            continue
        print("[precompute] split=%s charts=%d" % (split, len(ids)), flush=True)
        h, wvalid, nw, nwa, nf, fu = encode_split(
            model, cache, ids, dim, args.max_windows, window_frames,
            args.batch_charts, args.log_every, device, split)
        meta = dict(manifest)
        meta.pop("splits", None)
        meta.update({"split": split, "n_charts": int(len(ids))})
        path = out_dir / ("%s.parquet" % split)
        write_window_vectors(path, ids, h, wvalid, nw, nwa, nf, fu, dim, meta=meta)
        manifest["splits"][split] = {
            "path": str(path), "n_charts": int(len(ids)),
            "n_windows_used": int(nw.sum()),
            "n_windows_all": int(nwa.sum()),
            "coverage_mean": float((fu / np.maximum(nf, 1)).mean()),
            "bytes": int(path.stat().st_size),
            "sha256": sce.sha256_file(path),
        }
        print("[precompute] wrote %s (%d charts, %.1f MB)"
              % (path, len(ids), path.stat().st_size / 1e6), flush=True)

    manifest["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(manifest["splits"], indent=1), flush=True)
    print("[precompute] done in %s" % sce.human_time(time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
