"""Core-sequence readout for the whole-chart pooling experiment.

The frozen 30-token local encoder is already cached as one 512-d vector per
0.6 s core.  This module turns those sparse cores into a dense core grid,
splits long charts into <=1024-core segments, masks core spans for the
same-input pretraining, and runs the 512-d / 12-layer upper Transformer.
"""

from __future__ import annotations

import math
import sys
import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "data2vec_main") not in sys.path:
    sys.path.insert(0, str(_REPO / "data2vec_main"))

from d2v_main.model import TransformerStack  # noqa: E402

CORE_SECONDS = 0.6
DIM = 512
MAX_SEGMENT = 1024


# ------------------------------------------------------------------ geometry
def sinusoidal_pe(positions: torch.Tensor, dim: int = DIM) -> torch.Tensor:
    """Standard sinusoidal positions.  One position unit is one 0.6 s core."""
    pos = positions.reshape(-1).float()
    half = dim // 2
    div = torch.exp(
        torch.arange(0, half, device=pos.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, half))
    )
    args = pos[:, None] * div[None, :]
    pe = torch.zeros(pos.numel(), dim, device=pos.device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(args)
    pe[:, 1::2] = torch.cos(args[:, : pe[:, 1::2].shape[1]])
    return pe


def cores_from_frames(n_frames: int) -> int:
    n_tok = (int(n_frames) + 1) // 2
    return max(1, int(math.ceil(n_tok / 30.0)))


def segment_bounds(n_cores: int, max_len: int = MAX_SEGMENT) -> List[Tuple[int, int]]:
    """Equal split into ceil(L/max_len) segments; lengths differ by at most 1."""
    if n_cores <= 0:
        return []
    n_seg = max(1, int(math.ceil(n_cores / float(max_len))))
    base, rem = divmod(int(n_cores), n_seg)
    out: List[Tuple[int, int]] = []
    start = 0
    for i in range(n_seg):
        length = base + (1 if i < rem else 0)
        out.append((start, length))
        start += length
    assert start == n_cores
    return out


def span_mask(
    rng: np.random.Generator,
    length: int,
    ratio: float = 0.20,
    span_choices: Sequence[int] = (1, 2, 4),
    p: np.ndarray | None = None,
    max_attempts: int = 2000,
) -> np.ndarray:
    """Mask contiguous spans until ~ratio of slots are covered.

    If a judged core exists but the random mask missed all judged cores, force
    a small mask around one judged core so the sample always has a target.
    """
    mask = np.zeros(length, dtype=bool)
    if length <= 0:
        return mask
    target = max(1, int(round(ratio * length)))
    attempts = 0
    while int(mask.sum()) < target and attempts < max_attempts:
        span = int(rng.choice(np.asarray(span_choices, dtype=np.int64)))
        span = max(1, min(span, length))
        start = int(rng.integers(0, length - span + 1))
        mask[start : start + span] = True
        attempts += 1
    if p is not None and not bool((mask & (p > 0)).any()):
        judged = np.flatnonzero(p > 0)
        if judged.size:
            j = int(rng.choice(judged))
            mask[max(0, j - 1) : min(length, j + 2)] = True
    return mask


# --------------------------------------------------------------------- cache
class CoreCache:
    """Read one split of the fp16 core cache and restore the dense 0.6 s grid."""

    def __init__(self, root: str | Path, split: str):
        self.root = Path(root) / split
        idx = pd.read_parquet(self.root / "index.parquet")
        idx = idx.sort_values(["beatmap_id", "core_idx"], kind="stable").reset_index(drop=True)
        self.index = idx
        self.h = np.memmap(self.root / "h.bin", dtype=np.float16, mode="r").reshape(-1, DIM)
        if self.h.shape[0] != len(idx):
            raise ValueError(
                f"{self.root}: h.bin rows {self.h.shape[0]} != index rows {len(idx)}"
            )
        self._ci = idx.core_idx.to_numpy(np.int32)
        self._n = idx.n.to_numpy(np.float32)
        bid = idx.beatmap_id.to_numpy(np.int64)
        change = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1]])
        ends = np.r_[change[1:], len(bid)]
        self.offsets: Dict[int, Tuple[int, int]] = {
            int(bid[s]): (int(s), int(e)) for s, e in zip(change, ends)
        }
        self.chart_ids: List[int] = list(self.offsets)
        self.n_rows = len(idx)

    def chart(self, beatmap_id: int, n_cores: int) -> Tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[int(beatmap_id)]
        ci = self._ci[a:b]
        n = self._n[a:b]
        h = np.zeros((int(n_cores), DIM), dtype=np.float32)
        p = np.zeros(int(n_cores), dtype=np.float32)
        ok = (ci >= 0) & (ci < int(n_cores))
        if ok.any():
            h[ci[ok]] = np.asarray(self.h[a:b][ok], dtype=np.float32)
            p[ci[ok]] = n[ok]
        return h, p

    def h_stats(self, chunk: int = 50_000, max_rows: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Mean/std over judged cores, streamed; used to standardize the target."""
        dim = DIM
        total = np.zeros(dim, dtype=np.float64)
        total_sq = np.zeros(dim, dtype=np.float64)
        count = 0
        n_rows = self.n_rows if max_rows <= 0 else min(self.n_rows, int(max_rows))
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            x = np.asarray(self.h[a:b], dtype=np.float32)
            m = self._n[a:b] > 0
            if not bool(m.any()):
                continue
            xm = x[m].astype(np.float64)
            total += xm.sum(axis=0)
            total_sq += (xm * xm).sum(axis=0)
            count += int(m.sum())
        if count == 0:
            raise ValueError("no judged cores in cache")
        mean = total / count
        var = np.maximum(total_sq / count - mean * mean, 0.0)
        std = np.sqrt(var)
        std = np.maximum(std, 1e-6)
        return mean.astype(np.float32), std.astype(np.float32)


def load_chart_lengths(path: str | Path) -> Dict[int, int]:
    df = pd.read_parquet(path)
    if "n_frames" not in df.columns:
        raise ValueError(f"{path}: n_frames column missing")
    g = df.groupby("beatmap_id")["n_frames"].max()
    return {int(k): int(v) for k, v in g.items()}


def build_segments(
    cache: CoreCache,
    lengths: Dict[int, int],
    max_len: int = MAX_SEGMENT,
) -> List[Tuple[int, int, int, int]]:
    """Return (beatmap_id, start_core, segment_len, chart_len)."""
    out: List[Tuple[int, int, int, int]] = []
    missing = 0
    for bid in cache.chart_ids:
        nf = lengths.get(int(bid))
        if nf is None or nf <= 0:
            a, b = cache.offsets[int(bid)]
            n_cores = int(cache._ci[a:b].max()) + 1
            missing += 1
        else:
            n_cores = cores_from_frames(nf)
        for start, length in segment_bounds(n_cores, max_len):
            out.append((int(bid), int(start), int(length), int(n_cores)))
    if missing:
        print(f"[core-readout] WARN {missing} charts had no n_frames; used last core_idx")
    return out


def split_segments(
    segments: Sequence[Tuple[int, int, int, int]],
    split_table: str | Path,
    val_mod: int = 20,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """Hold out whole H4c chart blocks; fall back to a deterministic 1/val_mod."""
    blocks: Dict[int, object] = {}
    try:
        df = pd.read_parquet(split_table, columns=["beatmap_id", "split", "h4_block"])
        df = df[df["split"] == "train"]
        for bid, blk in df.drop_duplicates("beatmap_id")[["beatmap_id", "h4_block"]].itertuples(index=False):
            blocks[int(bid)] = blk
    except Exception as exc:  # old tables may not have h4_block
        print(f"[core-readout] WARN block map unavailable ({exc}); using hash fallback")

    def is_val(bid: int) -> bool:
        blk = blocks.get(int(bid))
        key = str(blk) if blk is not None else str(int(bid) % 1000)
        return zlib.crc32(key.encode("utf-8")) % val_mod == 0

    train, val = [], []
    for seg in segments:
        (val if is_val(seg[0]) else train).append(seg)
    if len(val) < 64:
        # h4_block can be a single split label ("train"), not a family id; fall
        # back to holding out whole charts, never segments of the same chart.
        print(f"[core-readout] WARN val only {len(val)} segments; falling back to every {val_mod}th chart")
        train, val = [], []
        for seg in segments:
            key = str(int(seg[0]))
            (val if zlib.crc32(key.encode("utf-8")) % val_mod == 0 else train).append(seg)
    return train, val


# --------------------------------------------------------------------- model
class CoreReadout(nn.Module):
    """512-d upper Transformer over core slots; CLS is the chart readout."""

    def __init__(
        self,
        dim: int = DIM,
        layers: int = 12,
        heads: int = 8,
        ff_mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.cls = nn.Parameter(torch.zeros(self.dim))
        self.mask_token = nn.Parameter(torch.zeros(self.dim))
        self.e_p = nn.Parameter(torch.zeros(self.dim))
        self.e_0 = nn.Parameter(torch.zeros(self.dim))
        # The real model is 512-d and uses the cached h_i directly; the
        # projection only exists for tiny CPU smokes with --dim != 512.
        self.in_proj = nn.Identity() if self.dim == DIM else nn.Linear(DIM, self.dim)
        self.stack = TransformerStack(
            dim=self.dim, layers=layers, heads=heads, ff_mult=ff_mult, dropout=dropout
        )
        self.head = nn.Linear(self.dim, DIM)

    def forward(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        mask: torch.Tensor,
        pad_mask: torch.Tensor,
        positions: torch.Tensor,
        causal: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, length, _ = h.shape
        pe = sinusoidal_pe(positions.reshape(-1), self.dim).view(b, length, self.dim)
        logp = torch.log1p(p.float()).unsqueeze(-1)
        empty = (p == 0).float().unsqueeze(-1)
        h_in = self.in_proj(h)
        u = h_in + pe + self.e_p.view(1, 1, -1) * logp + self.e_0.view(1, 1, -1) * empty
        masked = self.mask_token.view(1, 1, -1) + pe
        u = torch.where(mask.unsqueeze(-1), masked, u)
        cls = self.cls.view(1, 1, -1).expand(b, 1, self.dim)
        x = torch.cat([cls, u], dim=1)
        pad = torch.cat(
            [torch.zeros(b, 1, dtype=torch.bool, device=pad_mask.device), pad_mask], dim=1
        )
        src_mask = None
        if causal:
            total = x.size(1)
            src_mask = torch.triu(
                torch.ones(total, total, dtype=torch.bool, device=x.device), diagonal=1
            )
        out, _ = self.stack(
            x, key_padding_mask=pad, return_layers=False, src_mask=src_mask
        )
        core = out[:, 1:, :]
        return self.head(core), core, out[:, 0, :]
