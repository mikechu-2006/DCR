#!/usr/bin/env python3
"""Extract the windows beyond the 24-window prefix cap (val/test only).

For every chart whose 16 s non-overlapping window count exceeds --max-windows,
score windows [max_windows:] with the frozen encoder and save per-window
embeddings + note counts.  Train is intentionally not touched (long tail).
"""
from __future__ import annotations

import argparse
import sys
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path,
                    default=REPO / "runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt")
    ap.add_argument("--win-dir", type=Path, default=REPO / ".tmp_shared/f180/d300k_bld")
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--osu-dir", type=Path, default=REPO / "data/osu_cache")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-charts", type=int, default=4)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = Data2VecModel(cfg)
    load_model_state_expanded(model, ck, expand=False)
    spec = ChannelSpec.from_config(cfg)
    model.to(args.device).eval()

    df = pd.read_parquet(args.split_table)
    store = ChartStore(args.osu_dir, ids=sorted(df.beatmap_id.astype(int).unique()))
    cache = ChartCache(store, int(cfg["data"]["frame_hz"]),
                       int(round(float(cfg["data"]["window_sec"]) * cfg["data"]["frame_hz"])),
                       float(cfg["data"]["gaussian_sigma_ms"]),
                       int(round(float(cfg["data"]["min_valid_sec"]) * cfg["data"]["frame_hz"])),
                       spec=spec)

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        base = np.load(args.win_dir / f"win_{split}.npz")
        base_ids = base["chart_ids"].astype(np.int64)
        base_ptr = base["ptr"].astype(np.int64)
        base_nwin = np.diff(base_ptr)
        ids = sorted(set(base_ids.tolist()) & set(store.ids))
        us, ps, ptr, used = [], [], [0], []
        with torch.no_grad():
            for k in range(0, len(ids), args.batch_charts):
                chunk = ids[k:k + args.batch_charts]
                xs, valid, wn, counts = [], [], [], []
                for c in chunk:
                    events, n_frames = cache.get(c)
                    starts = window_starts(n_frames, cache.window_frames)[args.max_windows:]
                    if not starts:
                        continue
                    x, v = cache.build(c, starts)
                    xs.append(x); valid.append(v)
                    counts.append(len(starts)); used.append(c)
                    wn.append(window_note_counts(events, starts, cache.window_frames))
                if not xs:
                    continue
                x = torch.from_numpy(np.concatenate(xs)).to(args.device)
                v = torch.from_numpy(np.concatenate(valid)).to(args.device)
                t_out = (x.size(2) + 1) // 2
                vo = (v + 1) // 2
                vm = torch.arange(t_out, device=args.device)[None, :] < vo[:, None]
                f, _ = model.forward_student(x, vm, None)
                f = torch.nan_to_num(f.float(), nan=0.0, posinf=1e4, neginf=-1e4)
                w = vm.float().unsqueeze(-1)
                e = (f * w).sum(1) / w.sum(1).clamp_min(1.0)
                u = torch.nn.functional.normalize(e, dim=-1)
                us.append(u.cpu().numpy().astype(np.float16))
                ps.append(torch.from_numpy(np.concatenate(wn)).numpy().astype(np.float32))
                for n in counts:
                    ptr.append(ptr[-1] + n)
                print(f"[extra] {split} {k+len(chunk)}/{len(ids)} charts extra_windows={ptr[-1]}",
                      flush=True)
        if not us:
            print(f"[extra] {split}: no charts beyond cap", flush=True)
            continue
        np.savez_compressed(args.out_dir / f"extra_{split}.npz",
                            u=np.concatenate(us), p=np.concatenate(ps),
                            ptr=np.asarray(ptr, dtype=np.int64),
                            chart_ids=np.asarray(used, dtype=np.int64))
        print(f"[extra] {split}: charts={len(used)} windows={ptr[-1]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
