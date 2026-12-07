#!/usr/bin/env python3
"""Shared block-set cache, residual heads and helpers for the E3 order experiment.

Input: blocks_{split}.npz from scripts/extract_full_chart_blocks.py (30 s blocks
encoded independently, vec = judgement-weighted token mean).

Both heads share the same block projection, width, pooling and residual MLP:

  inv    : feat = [log1p(mass), ntok/1500, is_first, is_last]
  order  : feat += [t_center/60, (t_last_edge - t_center)/60] and the attention
           gets a learnable additive bias over signed buckets of t_j - t_i.

Blocks are stored bucket-padded by block count K so per-step batching is a
handful of index_select calls (no per-chart python loop).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK_TOKENS = 1500.0
BUCKETS = (8, 16, 32, 64, 128, 160)
N_REL_BUCKET = 16
REL_THRESH = (30.0, 60.0, 90.0, 120.0, 180.0, 300.0, 600.0)


def bucket_index(dt: torch.Tensor) -> torch.Tensor:
    """Signed bucket index in [0, 16) for a t_j - t_i matrix (seconds)."""
    absdt = dt.abs()
    thr = torch.tensor(REL_THRESH, dtype=dt.dtype, device=dt.device)
    b = torch.bucketize(absdt, thr)
    return b.to(torch.long) + 8 * (dt > 0).to(torch.long)


class BlockStore:
    """Bucket-padded block tensors for one split (all tensors on --device)."""

    def __init__(self, npz_path, order: bool, device="cuda"):
        z = np.load(npz_path)
        ids = z["ids"].astype(np.int64)
        vec = z["vec"].astype(np.float32)
        mass = z["mass"].astype(np.float32)
        ntok = z["ntok"].astype(np.float32)
        sf = z["start_frame"].astype(np.float64)
        ef = z["end_frame"].astype(np.float64)
        if ids.size == 0:
            raise SystemExit("empty block cache: " + str(npz_path))
        starts = np.concatenate([[0], np.flatnonzero(np.diff(ids)) + 1])
        counts = np.diff(np.concatenate([starts, [len(ids)]]))
        self.chart_ids = ids[starts]
        self.n_charts = int(starts.size)
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.K = counts.astype(np.int64)
        self.order = bool(order)  # kept for provenance; feat always has 6 cols
        self.device = device
        t_center = (sf + ef) / 2.0 / 100.0
        self.chart_dur = (np.maximum.reduceat(ef, starts) / 100.0).astype(np.float32)
        chart_of_block = np.repeat(np.arange(self.n_charts), counts)
        self.t_center = t_center.astype(np.float32)
        self.chart_of_block = chart_of_block
        self.ntok_raw = ntok
        self.all_full = np.minimum.reduceat(
            (ntok == BLOCK_TOKENS).astype(np.int8), starts).astype(bool)
        b = np.searchsorted(np.asarray(BUCKETS), counts, side="left")
        self.bucket_of_chart = b.astype(np.int64)
        self.row_in_bucket = np.zeros(self.n_charts, np.int64)
        self.buckets = []
        for bi in range(len(BUCKETS)):
            sel = np.flatnonzero(self.bucket_of_chart == bi)
            if sel.size == 0:
                self.buckets.append(None)
                continue
            self.row_in_bucket[sel] = np.arange(sel.size)
            kmax = int(self.K[sel].max())
            n = int(sel.size)
            bvec = np.zeros((n, kmax, vec.shape[1]), np.float16)
            bmass = np.zeros((n, kmax), np.float32)
            bntok = np.zeros((n, kmax), np.float32)
            btime = np.zeros((n, kmax), np.float32)
            bmask = np.zeros((n, kmax), np.bool_)
            for j, ci in enumerate(sel):
                a, e = self.offsets[ci], self.offsets[ci + 1]
                k = int(e - a)
                bvec[j, :k] = vec[a:e].astype(np.float16)
                bmass[j, :k] = mass[a:e]
                bntok[j, :k] = ntok[a:e]
                btime[j, :k] = self.t_center[a:e]
                bmask[j, :k] = True
            self.buckets.append({
                "charts": sel,
                "vec": torch.as_tensor(bvec, device=device),
                "mass": torch.as_tensor(bmass, device=device),
                "ntok": torch.as_tensor(bntok, device=device),
                "time": torch.as_tensor(btime, device=device),
                "mask": torch.as_tensor(bmask, device=device),
                "dur": torch.as_tensor(self.chart_dur[sel], device=device),
            })

    feat_dim = 6

    def eligible_internal_full(self, kmin=6):
        """Charts whose internal slots (1..K-2) are all full 30 s blocks."""
        ok = np.zeros(self.n_charts, dtype=bool)
        for ci in range(self.n_charts):
            k = int(self.K[ci])
            if k < int(kmin):
                continue
            a = int(self.offsets[ci])
            ok[ci] = bool(np.all(self.ntok_raw[a + 1:a + k - 1] == BLOCK_TOKENS))
        return ok

    def feat(self, mass, ntok, mask, time, dur):
        """Build the head input features on the fly (content permutable)."""
        B, K = mask.shape
        first = torch.zeros(B, K, dtype=mass.dtype, device=mass.device)
        last = torch.zeros(B, K, dtype=mass.dtype, device=mass.device)
        first[:, 0] = 1.0
        last.scatter_(1, (mask.sum(1, keepdim=True) - 1).clamp_min(0), 1.0)
        feats = [torch.log1p(mass), ntok / BLOCK_TOKENS, first, last,
                 time / 60.0, (dur[:, None] - time) / 60.0]
        return torch.stack(feats, dim=-1)

    def gather(self, chart_idx, permute=False, rng=None, perm_fn=None):
        """Yield (pos, vec, feat, time, mask) chunks for the given chart indices.

        permute=True shuffles the *content* (vec, mass, ntok) of the internal
        slots while positions/times/first/last stay with the slots.
        """
        chart_idx = np.asarray(chart_idx, np.int64)
        out = []
        for bi in range(len(BUCKETS)):
            bk = self.buckets[bi]
            if bk is None:
                continue
            sel = np.flatnonzero(self.bucket_of_chart[chart_idx] == bi)
            if sel.size == 0:
                continue
            rows = torch.as_tensor(self.row_in_bucket[chart_idx[sel]], device=self.device)
            vec = bk["vec"].index_select(0, rows)
            mass = bk["mass"].index_select(0, rows)
            ntok = bk["ntok"].index_select(0, rows)
            time = bk["time"].index_select(0, rows)
            mask = bk["mask"].index_select(0, rows)
            dur = bk["dur"].index_select(0, rows)
            if permute or perm_fn is not None:
                K = mask.shape[1]
                if rng is None:
                    rng = np.random.default_rng(0)
                idx_np = np.tile(np.arange(K, dtype=np.int64), (mask.shape[0], 1))
                for j in range(mask.shape[0]):
                    k = int(mask[j].sum().item())
                    if k > 3:
                        if perm_fn is not None:
                            idx_np[j, :k] = perm_fn(k, rng)
                        else:
                            idx_np[j, 1:k - 1] = rng.permutation(k - 2) + 1
                idx = torch.as_tensor(idx_np, device=self.device)
                vec = torch.gather(vec, 1, idx.unsqueeze(-1).expand(-1, -1, vec.shape[-1]))
                mass = torch.gather(mass, 1, idx)
                ntok = torch.gather(ntok, 1, idx)
            feat = self.feat(mass, ntok, mask, time, dur)
            out.append((sel, vec.float(), feat, time, mask))
        return out

class BlockLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.heads = int(heads)
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ff, d), nn.Dropout(dropout))

    def forward(self, x, bias, mask):
        h = self.norm1(x)
        B, K, _ = x.shape
        pad = torch.zeros(B, 1, 1, K, dtype=x.dtype, device=x.device)
        pad = pad.masked_fill(~mask[:, None, None, :], float("-inf"))
        am = pad.expand(B, self.heads, K, K) if bias is None else bias + pad
        am = am.reshape(B * self.heads, K, K)
        a, _ = self.attn(h, h, h, attn_mask=am, need_weights=False)
        x = x + a
        x = x + self.ff(self.norm2(x))
        return x


class BlockHead(nn.Module):
    """Set encoder over chart blocks; returns a chart-level score residual."""

    def __init__(self, in_dim: int, feat_dim: int, order: bool, d: int = 256,
                 heads: int = 4, ff: int = 512, layers: int = 2,
                 dropout: float = 0.1, hidden: int = 128):
        super().__init__()
        self.order = bool(order)
        self.inp = nn.Linear(in_dim + feat_dim, d)
        self.layers = nn.ModuleList(
            [BlockLayer(d, heads, ff, dropout) for _ in range(int(layers))])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)
        self.rel_bias = nn.Parameter(torch.zeros(int(heads), N_REL_BUCKET)) if order else None

    def forward(self, vec, feat, time, mask):
        if not self.order and feat.shape[-1] > 4:
            feat = feat.clone()
            feat[..., 4:] = 0.0
        x = self.inp(torch.cat([vec, feat], dim=-1))
        bias = None
        if self.order:
            dt = time.unsqueeze(-1) - time.unsqueeze(-2)
            idx = bucket_index(dt)
            bias = self.rel_bias[:, idx].permute(1, 0, 2, 3)
        for layer in self.layers:
            x = layer(x, bias, mask)
        x = self.norm(x)
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.head(pooled).squeeze(-1)


def residual(model, store, chart_idx, permute=False, rng=None, perm_fn=None):
    """Chart-level residual scores (torch float32 on the store's device)."""
    chart_idx = np.asarray(chart_idx, np.int64)
    out = torch.zeros(len(chart_idx), dtype=torch.float32, device=store.device)
    with torch.no_grad():
        for sel, vec, feat, time, mask in store.gather(
                chart_idx, permute=permute, rng=rng, perm_fn=perm_fn):
            r = model(vec, feat, time, mask)
            out[torch.as_tensor(sel, device=store.device)] = r
    return out


def score_charts(model, store, chart_idx, sbase, permute=False, rng=None, perm_fn=None):
    """base score + residual as a numpy float64 vector."""
    r = residual(model, store, chart_idx, permute=permute, rng=rng,
                 perm_fn=perm_fn).cpu().numpy()
    return np.asarray(sbase, np.float64) + r.astype(np.float64)


def save_scores(path, chart_ids, scores):
    import pandas as pd
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"beatmap_id": np.asarray(chart_ids, np.int64),
                  "x": np.asarray(scores, np.float64)}).to_parquet(path, index=False)


def assert_chart_ids(store, emb_ids, label=""):
    if not np.array_equal(store.chart_ids, np.asarray(emb_ids, np.int64)):
        raise SystemExit("block cache chart ids do not match embeddings "
                         + label + ": " + str(store.chart_ids[:5]) + " vs "
                         + str(np.asarray(emb_ids, np.int64)[:5]))