#!/usr/bin/env python
"""Frozen full-chart content extraction for the 2026-11-29 probe.

Modes
-----
window24 : existing 16 s window path (all non-overlapping windows, per-window
           sinusoidal PE 0..799, full 800-token attention), mean over valid
           tokens weighted across windows, L2.  Reproduces the Linear-arm
           content table (B1r sanity check).
blockdiag: one capped full-chart sequence (<= max_frames), continuous PE,
           each 800-token (16 s) block attends only within itself (B2).
sliding  : same full-chart input/PE, but each token attends +/- window tokens
           (default 384) across block boundaries (B3).

The encoder is frozen; only forward passes are run.  Output is
beatmap_id + 512-d L2-normalised embedding, the format expected by
scripts/step2_cm3p_rank.py (_load_content looks for embedding/element/vector).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec, build_attribute_window  # noqa: E402
from d2v_main.charts import ChartStore, build_window, window_starts  # noqa: E402
from d2v_main.checkpoint import load_model_state_expanded  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from d2v_main.model import Data2VecModel, SinusoidalPositionalEncoding  # noqa: E402
from step2_chart_encoder import ChartCache  # noqa: E402

try:  # torch >= 2.5
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except Exception as exc:  # pragma: no cover
    create_block_mask = flex_attention = None
    _FLEX_IMPORT_ERROR = exc
else:
    _FLEX_IMPORT_ERROR = None


class FlexBlock(nn.Module):
    """Pre-norm Transformer block with the same parameter names as
    nn.TransformerEncoderLayer, but attention is FlexAttention with a BlockMask."""

    def __init__(self, dim: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(dim, dim * ff_mult)
        self.linear2 = nn.Linear(dim * ff_mult, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, block_mask) -> torch.Tensor:
        h = self.norm1(x)
        w = self.self_attn.in_proj_weight
        b = self.self_attn.in_proj_bias
        qkv = F.linear(h, w, b)
        q, k, v = qkv.chunk(3, dim=-1)
        bsz, seq, dim = q.shape
        heads = self.self_attn.num_heads
        dh = dim // heads
        q = q.view(bsz, seq, heads, dh).transpose(1, 2)
        k = k.view(bsz, seq, heads, dh).transpose(1, 2)
        v = v.view(bsz, seq, heads, dh).transpose(1, 2)
        a = flex_attention(q, k, v, block_mask=block_mask)
        a = a.transpose(1, 2).reshape(bsz, seq, dim)
        a = self.self_attn.out_proj(a)
        x = x + self.dropout1(a)
        h = self.norm2(x)
        x = x + self.dropout2(self.linear2(self.dropout(F.gelu(self.linear1(h)))))
        return x


class FlexStack(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int, ff_mult: int,
                 dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([
            FlexBlock(dim, heads, ff_mult, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, block_mask) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, block_mask)
        return self.norm(x)


def load_model(ckpt_path: str, config: str, device: torch.device) -> tuple[Data2VecModel, dict, ChannelSpec]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ck.get("cfg"), dict):
        cfg = ck["cfg"]
    else:
        cfg = load_config(config)
    spec = ChannelSpec.from_config(cfg)
    model = Data2VecModel(cfg)
    load_model_state_expanded(model, ck, expand=False)
    model.to(device).eval()
    return model, cfg, spec


def build_full(cache: ChartCache, cid: int, max_frames: int):
    events, n_frames = cache.get(cid)
    frames = max(0, min(int(max_frames), int(n_frames)))
    if frames <= 0:
        return None, 0
    attrs = cache.get_attrs(cid)
    window = build_window(events, 0, frames, cache.frame_hz, cache.sigma_ms)
    if cache.use_attributes:
        if attrs is not None:
            block = build_attribute_window(
                attrs, 0, frames, cache.frame_hz, cache.spec, cache.sigma_ms)
        else:
            block = np.zeros((cache.spec.n_channels - 8, frames), np.float32)
        window = np.concatenate([window, block], axis=0)
    return window, frames


def content_window24(model: Data2VecModel, cache: ChartCache, cid: int) -> np.ndarray | None:
    events, n_frames = cache.get(cid)
    starts = window_starts(n_frames, cache.window_frames)
    if not starts:
        starts = [0]
    x, valid = cache.build(cid, starts)
    dev = model_device(model)
    x = torch.from_numpy(x).to(dev)
    valid = torch.from_numpy(valid).to(dev)
    t_out = (x.size(2) + 1) // 2
    vo = (valid + 1) // 2
    vm = torch.arange(t_out, device=dev)[None, :] < vo[:, None]
    with torch.no_grad():
        out, _ = model.forward_student(x, vm, None)
    out = out.float()
    w = vm.float().unsqueeze(-1)
    win = (out * w).sum(1) / w.sum(1).clamp_min(1.0)
    vec = (win * vo.float()[:, None]).sum(0) / vo.float().sum().clamp_min(1.0)
    vec = vec.cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else None


def content_track(model: Data2VecModel, cache: ChartCache, cid: int,
                  max_windows: int, group: int) -> np.ndarray | None:
    """24 windows as parallel tracks inside one 16 s span.

    Each window is encoded by the shared pretrained stem, then `group`
    consecutive tracks are averaged *before* the Transformer trunk, so the
    trunk always sees 800 tokens with the pretrained 0..799 positions.
    `group <= 0` (or >= K) averages all K tracks into a single 800-token
    sequence: the full "mean-then-encode" collapse.  `group == 2` keeps 12
    independent 800-token sequences (the equal-compute control).
    """
    events, n_frames = cache.get(cid)
    wf = cache.window_frames
    starts = window_starts(n_frames, wf)
    if not starts:
        starts = [0]
    if max_windows > 0:
        starts = starts[:max_windows]
    x, valid = cache.build(cid, starts)
    dev = model_device(model)
    x = torch.from_numpy(x).to(dev)
    valid = torch.from_numpy(valid).to(dev)
    t_out = (x.size(2) + 1) // 2
    vo = (valid + 1) // 2
    tok_mask = torch.arange(t_out, device=dev)[None, :] < vo[:, None]   # (K, T)
    k = x.size(0)
    g = int(group) if 0 < int(group) < k else k
    n_groups = (k + g - 1) // g
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=dev.type == "cuda"):
        f = model.conv(x)                                               # (K, T, D)
        pad = n_groups * g - k
        if pad:
            f = torch.cat([f, f.new_zeros(pad, f.size(1), f.size(2))], 0)
            tok_mask = torch.cat([tok_mask, torch.zeros(
                pad, tok_mask.size(1), dtype=torch.bool, device=dev)], 0)
        f = f.view(n_groups, g, t_out, -1)
        m = tok_mask.view(n_groups, g, t_out).float()
        count = m.sum(1)                                                # (G, T)
        tok = (f * m.unsqueeze(-1)).sum(1) / count.clamp_min(1.0).unsqueeze(-1)
        tok = model.pos(tok)
        out, _ = model.student(tok, key_padding_mask=count <= 0)
    out = out.float()
    w = count.unsqueeze(-1)
    gvec = (out * w).sum(1) / w.sum(1).clamp_min(1.0)                    # (G, D)
    gw = count.sum(1)                                                    # (G,)
    vec = (gvec * gw.unsqueeze(-1)).sum(0) / gw.sum().clamp_min(1.0)
    vec = vec.cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else None


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def block_mask_for(mode: str, valid: int, length: int, window: int,
                   heads: int, device: torch.device):
    def mask_mod(b, h, q, k):
        ok = (q < valid) & (k < valid)
        if mode == "blockdiag":
            ok = ok & (q // 800 == k // 800)
        else:
            ok = ok & ((q - k).abs() <= window)
        return ok

    return create_block_mask(mask_mod, B=1, H=heads, Q_LEN=length, KV_LEN=length,
                             device=device)


def content_full(model: Data2VecModel, flex: FlexStack, cache: ChartCache, cid: int,
                 mode: str, window: int, max_frames: int, pe: SinusoidalPositionalEncoding,
                 heads: int) -> np.ndarray | None:
    raw, valid = build_full(cache, cid, max_frames)
    if raw is None:
        return None
    dev = model_device(model)
    x = torch.from_numpy(raw[None]).to(dev)
    l_in = x.size(2)
    l_out = (l_in + 1) // 2
    valid_out = max(1, (valid + 1) // 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=dev.type == "cuda"):
        f = model.conv(x)
        f = pe(f)
        bm = block_mask_for(mode, valid_out, l_out, window, heads, f.device)
        out = flex(f, bm)
    out = out.float()
    mask = (torch.arange(l_out, device=out.device) < valid_out).float()
    vec = (out[0] * mask[:, None]).sum(0) / mask.sum().clamp_min(1.0)
    vec = vec.cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--attn-mode",
                    choices=["window24", "blockdiag", "sliding", "track"],
                    default="window24")
    ap.add_argument("--window", type=int, default=384,
                    help="left/right sliding window in 50 Hz tokens")
    ap.add_argument("--max-windows", type=int, default=0,
                    help="track mode: cap on 16 s windows (0 = all)")
    ap.add_argument("--track-group", type=int, default=0,
                    help="track mode: tracks averaged per group "
                         "(0 or >= K = full collapse)")
    ap.add_argument("--max-frames", type=int, default=38400,
                    help="cap at 24 x 16 s = 38,400 frames = 19,200 tokens")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--strict", action="store_true",
                    help="re-raise per-chart errors instead of skipping")
    args = ap.parse_args()

    if args.attn_mode in ("blockdiag", "sliding") and flex_attention is None:
        raise SystemExit(f"flex_attention unavailable: {_FLEX_IMPORT_ERROR}")

    device = torch.device(args.device)
    if args.attn_mode in ("blockdiag", "sliding") and device.type != "cuda":
        raise SystemExit("blockdiag/sliding need a CUDA device for flex_attention")
    model, cfg, spec = load_model(args.ckpt, args.config, device)
    heads = int(cfg["model"]["heads"])
    frame_hz = int(cfg["data"]["frame_hz"])
    window_frames = int(round(float(cfg["data"]["window_sec"]) * frame_hz))
    cache = ChartCache(
        ChartStore(args.osu_dir), frame_hz, window_frames,
        float(cfg["data"]["gaussian_sigma_ms"]),
        int(round(float(cfg["data"]["min_valid_sec"]) * frame_hz)), spec=spec)
    ids = sorted(int(x) for x in cache.store.ids)
    if args.limit:
        ids = ids[: args.limit]

    flex = None
    pe = None
    if args.attn_mode in ("blockdiag", "sliding"):
        m = cfg["model"]
        flex = FlexStack(
            int(m["dim"]), int(m["layers"]), int(m["heads"]),
            int(m["ff_mult"]), float(m["dropout"])).to(device).eval()
        flex.load_state_dict(model.student.state_dict(), strict=True)
        pe = SinusoidalPositionalEncoding(int(m["dim"]), 20480).to(device)
        if int(m["heads"]) != heads:
            raise SystemExit("heads mismatch")
        if args.max_frames // 2 > 20480:
            raise SystemExit("max_frames/2 > PE max_len 20480")

    rows = []
    t0 = time.time()
    for i, cid in enumerate(ids):
        try:
            if args.attn_mode == "window24":
                vec = content_window24(model, cache, cid)
            elif args.attn_mode == "track":
                vec = content_track(model, cache, cid, args.max_windows,
                                    args.track_group)
            else:
                vec = content_full(model, flex, cache, cid, args.attn_mode,
                                   args.window, args.max_frames, pe, heads)
        except Exception as exc:  # keep going, report count
            if args.strict:
                raise
            print(f"[extract] skip {cid}: {exc}", flush=True)
            vec = None
        if vec is None:
            continue
        rows.append({"beatmap_id": int(cid), "embedding": vec})
        if (i + 1) % args.log_every == 0:
            print(f"[extract] {i+1}/{len(ids)} elapsed={time.time()-t0:.0f}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    if device.type == "cuda":
        print(f"[extract] peak_cuda_mem_gb={torch.cuda.max_memory_allocated()/1e9:.2f}",
              flush=True)
    print(f"[extract] wrote {out} rows={len(rows)} elapsed={time.time()-t0:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
