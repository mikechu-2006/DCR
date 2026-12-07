#!/usr/bin/env python3
"""Extract per-token chart states (h_i, p_i) from a frozen full-chart model.

Only tokens with judgement mass p_i > 0 are stored, in chart order, mirroring the
h.bin + index.parquet layout of scripts/extract_token_states.py.  Rows for one
chart are contiguous (manifest sorted by beatmap_id, segment_idx), which lets the
learned-token-weight trainer treat each chart as one slice.

Sharding is by beatmap_id % num_shards so a chart never crosses shards.

  h{_sK}.bin              raw float16 [N_rows, dim]
  index{_sK}.parquet      beatmap_id, segment_idx, token_idx, p_i, row
  charts{_sK}.parquet     beatmap_id, split, row_start, n_rows, mass, n_segments
  manifest{_sK}.json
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from dcr.full_chart_encoder import FullChartModel  # noqa: E402
from extract_full_chart_embed import ARMS, EmbDataset, collate  # noqa: E402


def log(msg):
    print(f"[fc_tok] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--compile-flex", type=int, default=0,
                    help="CPU only: torch.compile the flex-attention kernel (sparse, fused)")
    ap.add_argument("--cpu-attn", choices=["flext", "banded"], default="flext",
                    help="CPU attention path: flext=unfused flex_attention, banded=dcr.full_chart_cpu")
    ap.add_argument("--cpu-bf16", type=int, default=0,
                    help="CPU only: run the forward under bfloat16 autocast")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arm = ck.get("args", {}).get("arm")
    if arm not in ARMS:
        raise SystemExit(f"checkpoint has no valid arm: {arm!r}")
    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])
    pm = ARMS[arm]
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=float(ck.get("args", {}).get("dropout", 0.1)),
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=23000, local_layers=pm["local_layers"],
        window=128, global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"],
    )
    model.load_state_dict(ck["model"])
    model.to(args.device).eval()
    if torch.device(args.device).type == "cpu" and args.compile_flex:
        import dcr.full_chart_encoder as fce
        try:
            import torch._inductor.config as _ind
            _ind.split_reductions = False
        except Exception:
            pass
        _compiled_flex = torch.compile(fce._raw_flex, dynamic=True)
        fce._flex_attn = lambda q, k, v, block_mask: _compiled_flex(q, k, v, block_mask=block_mask)
        print("[fc_tok] CPU: using torch.compile(flex_attention) sparse path", flush=True)
    dim = int(pm["dim"])
    log(f"ckpt={args.ckpt} arm={arm} step={ck.get('step')} dim={dim} device={args.device}")

    man = pd.read_parquet(args.manifest)
    want = [x.strip() for x in args.splits.split(",") if x.strip()]
    man = man[man.split.isin(want)].copy()
    if args.num_shards > 1:
        man = man[man.beatmap_id.astype(np.int64) % args.num_shards == args.shard_index].copy()
    if args.limit_charts:
        keep = set(sorted(man.beatmap_id.unique())[: args.limit_charts])
        man = man[man.beatmap_id.isin(keep)]
    man = man.sort_values(["beatmap_id", "segment_idx"]).reset_index(drop=True)
    sfx = "" if args.num_shards == 1 else f"_s{args.shard_index}"
    log(f"segments={len(man)} charts={man.beatmap_id.nunique()} shard={args.shard_index}/{args.num_shards}")

    dtype = np.float16 if args.dtype == "fp16" else np.float32
    h_path = out / f"h{sfx}.bin"
    idx_rows = {k: [] for k in ("beatmap_id", "segment_idx", "token_idx", "p_i", "row")}
    chart_rows = []
    n_rows = 0
    max_rows = int(man.n_tokens.sum())
    max_chart_tokens = 0

    ds = EmbDataset(man, spec, frame_hz, sigma_ms)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        collate_fn=collate, drop_last=False)
    t0 = time.time()
    cur_bid = None
    cur_start = 0
    cur_mass = 0.0
    cur_segs = 0
    seg_done = 0
    seen_charts = 0
    with open(h_path, "wb") as fh:
        for bi, batch in enumerate(loader):
            x = batch["x"].to(args.device, non_blocking=True)
            valid = batch["valid"].to(args.device)
            p = batch["p"].to(args.device)
            with torch.no_grad():
                if args.cpu_attn == "banded":
                    from dcr.full_chart_cpu import forward_student_cpu
                    if args.cpu_bf16 and torch.device(args.device).type == "cpu":
                        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                            h, _, _ = forward_student_cpu(model, x, valid)
                    else:
                        h, _, _ = forward_student_cpu(model, x, valid)
                else:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        enabled=torch.device(args.device).type == "cuda"):
                        h, _, _ = model.forward_student(x, valid, None)
            h = h.float()
            for j in range(h.shape[0]):
                bid = int(batch["bid"][j])
                seg = int(batch["seg"][j])
                v = int(valid[j])
                pj = p[j, :v]
                keep = torch.nonzero(pj > 0, as_tuple=False).squeeze(-1)
                if keep.numel() == 0:
                    continue
                rows = h[j, keep].to("cpu", dtype=torch.float16 if dtype == np.float16 else torch.float32).numpy()
                m = int(rows.shape[0])
                if bid != cur_bid:
                    if cur_bid is not None:
                        chart_rows.append((cur_bid, int(cur_start), n_rows - int(cur_start),
                                           float(cur_mass), int(cur_segs)))
                    cur_bid = bid
                    cur_start = n_rows
                    cur_mass = 0.0
                    cur_segs = 0
                fh.write(rows.tobytes())
                idx_rows["beatmap_id"].append(np.full(m, bid, np.int64))
                idx_rows["segment_idx"].append(np.full(m, seg, np.int16))
                idx_rows["token_idx"].append(keep.cpu().numpy().astype(np.int32))
                idx_rows["p_i"].append(pj[keep].float().cpu().numpy())
                idx_rows["row"].append(np.arange(n_rows, n_rows + m, dtype=np.int64))
                n_rows += m
                cur_mass += float(pj[keep].sum())
                cur_segs += 1
                max_chart_tokens = max(max_chart_tokens, n_rows - int(cur_start))
            seg_done += int(h.shape[0])
            if (bi + 1) % 50 == 0:
                el = time.time() - t0
                log(f"batch={bi + 1}/{len(loader)} segs={seg_done} rows={n_rows} "
                    f"{seg_done / max(el, 1e-9):.1f} seg/s eta={el * (len(loader) - bi - 1) / (bi + 1):.0f}s")
    if cur_bid is not None:
        chart_rows.append((cur_bid, int(cur_start), n_rows - int(cur_start), float(cur_mass), int(cur_segs)))

    index = pd.DataFrame({k: np.concatenate(v) if v else np.zeros(0) for k, v in idx_rows.items()})
    index.to_parquet(out / f"index{sfx}.parquet", index=False)
    charts = pd.DataFrame(chart_rows, columns=["beatmap_id", "row_start", "n_rows", "mass", "n_segments"])
    split_map = man.drop_duplicates("beatmap_id").set_index("beatmap_id")["split"].to_dict()
    charts["split"] = [split_map.get(int(b), "") for b in charts.beatmap_id]
    charts.to_parquet(out / f"charts{sfx}.parquet", index=False)
    meta = {
        "ckpt": str(args.ckpt), "arm": arm, "step": ck.get("step"), "dim": dim,
        "dtype": args.dtype, "num_shards": args.num_shards, "shard_index": args.shard_index,
        "segments": int(len(man)), "charts": int(man.beatmap_id.nunique()),
        "n_rows": int(n_rows), "max_rows": max_rows, "max_chart_tokens": int(max_chart_tokens),
        "p_mass": float(charts.mass.sum()), "elapsed_s": round(time.time() - t0, 1),
        "h_bytes": int(n_rows * dim * np.dtype(dtype).itemsize),
        "splits": man.groupby("split").size().to_dict(),
    }
    (out / f"manifest{sfx}.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"wrote {h_path} rows={n_rows} bytes={meta['h_bytes']} elapsed={meta['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
