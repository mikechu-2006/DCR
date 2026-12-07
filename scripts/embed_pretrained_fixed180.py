#!/usr/bin/env python3
"""Extract frozen a20d pretrained chart embeddings on the fixed180 cohort.

No behaviour fine-tuning: the encoder is the H4c a20d SSL checkpoint, used as a
frozen feature extractor.  Chart vector = per-window valid-frame mean, then
judgement-count weighted over windows, L2-normalised (same pooling as the D
retrain, so a linear BT probe on top is the "pretrained only, no finetune" arm).

Outputs one npz per split with ids (int64) and z (float16 [n,512]).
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data2vec_main"))
sys.path.insert(0, str(REPO / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore, window_starts  # noqa: E402
from d2v_main.checkpoint import load_model_state_expanded  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from step2_chart_encoder import ChartCache, window_note_counts  # noqa: E402


def embed_charts(model, cache: ChartCache, chart_ids, max_windows: int,
                 device: torch.device, batch_charts: int = 8):
    out = {}
    with torch.no_grad():
        for i in range(0, len(chart_ids), batch_charts):
            chunk = chart_ids[i:i + batch_charts]
            xs, valid, wc, wn = [], [], [], []
            for c in chunk:
                events, n_frames = cache.get(c)
                starts = window_starts(n_frames, cache.window_frames)
                if max_windows > 0:
                    starts = starts[:max_windows]
                if not starts:
                    starts = [0]
                x, v = cache.build(c, starts)
                xs.append(x); valid.append(v)
                wc.extend([len(xs) - 1] * len(starts))
                wn.append(window_note_counts(events, starts, cache.window_frames))
            x = torch.from_numpy(np.concatenate(xs)).to(device)
            v = torch.from_numpy(np.concatenate(valid)).to(device)
            wc_t = torch.tensor(wc, dtype=torch.long, device=device)
            wt = torch.from_numpy(np.concatenate(wn)).to(device).float()
            t_out = (x.size(2) + 1) // 2
            vo = (v + 1) // 2
            vm = torch.arange(t_out, device=device)[None, :] < vo[:, None]
            f, _ = model.forward_student(x, vm, None)
            f = torch.nan_to_num(f.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            w = vm.float().unsqueeze(-1)
            wv = (f * w).sum(1) / w.sum(1).clamp_min(1.0)
            vec = torch.zeros(len(chunk), wv.size(1), device=device)
            den = torch.zeros(len(chunk), device=device)
            vec.index_add_(0, wc_t, wv * wt[:, None])
            den.index_add_(0, wc_t, wt)
            den_frames = torch.zeros_like(den)
            den_frames.index_add_(0, wc_t, vo.float())
            den = torch.where(den > 0, den, den_frames)
            z = torch.nn.functional.normalize(vec / den.clamp_min(1.0)[:, None], dim=-1)
            z = z.cpu().numpy().astype(np.float16)
            for j, c in enumerate(chunk):
                out[int(c)] = z[j]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path,
                    default=REPO / "runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt")
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--osu-dir", type=Path, default=REPO / "data/osu_cache")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--batch-charts", type=int, default=8)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg")
    if not cfg:
        raise SystemExit("checkpoint has no cfg")
    model = Data2VecModel(cfg)
    info = load_model_state_expanded(model, ck, expand=False)
    spec = ChannelSpec.from_config(cfg)
    model.to(device).eval()
    print(f"[pretrained-embed] ckpt={args.ckpt} step={ck.get('step')} "
          f"channels={spec.n_channels} expand={info}", flush=True)

    df = pd.read_parquet(args.split_table)
    store = ChartStore(args.osu_dir, ids=sorted(df.beatmap_id.astype(int).unique().tolist()))
    cache = ChartCache(store, int(cfg["data"]["frame_hz"]),
                       int(round(float(cfg["data"]["window_sec"]) * cfg["data"]["frame_hz"])),
                       float(cfg["data"]["gaussian_sigma_ms"]),
                       int(round(float(cfg["data"]["min_valid_sec"]) * cfg["data"]["frame_hz"])),
                       spec=spec)
    manifest = {"checkpoint": str(args.ckpt), "step": ck.get("step"),
                "channels": int(spec.n_channels), "max_windows": int(args.max_windows),
                "pooling": "judgement-count weighted chart pooling",
                "splits": {}}
    for split in ("train", "val", "test"):
        ids = sorted(set(df.loc[df.split == split, "beatmap_id"].astype(int)) & set(store.ids))
        if args.limit_charts:
            ids = ids[:args.limit_charts]
        t0 = time.time()
        zmap = embed_charts(model, cache, ids, args.max_windows, device, args.batch_charts)
        ids_arr = np.array(list(zmap.keys()), dtype=np.int64)
        z = np.stack([zmap[int(c)] for c in ids_arr]).astype(np.float16)
        np.savez_compressed(out / f"emb_{split}.npz", ids=ids_arr, z=z)
        manifest["splits"][split] = {"charts": int(len(ids_arr)), "sec": round(time.time() - t0, 1)}
        print(f"[pretrained-embed] {split}: charts={len(ids_arr)} sec={time.time()-t0:.1f}", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "DONE").write_text("DONE\n")
    print("[pretrained-embed] DONE", flush=True)


if __name__ == "__main__":
    main()
