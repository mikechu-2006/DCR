"""Level-2 cross-window Transformer for the hierarchical chart encoder.

Route: a chart is cut into 16 s windows.  Level 1 (the existing a20d audio-style
encoder) turns each window into one 512-d vector; the current chart vector is the
valid-frame-weighted mean of those window vectors, so the model cannot tell a
hard section at the start from a uniform chart or a single spike.  Level 2 is a
small all-to-all Transformer over the *window vectors*, so windows can interact
before the chart vector is formed.

    h_w  = level-1 window vector (valid-frame mean inside the window)
    seq  = [CLS] (+ [EXT]) + [h_0 + p_0, ..., h_{W-1} + p_{W-1}]
    c    = seq[CLS]                              # level-2 chart vector
    z    = L2(c)
    d    = ChartHead(z) (+ ext_skip(x_ext))      # optional end-to-end ext5 skip

Notes
-----
* p_w is a sinusoidal encoding of the *physical* 16 s window index
  (start // window_frames), not the position inside a random-K training batch.
  Windows are only ordered; a masked (padded) window never attends and is never
  attended to.
* No causal mask: window order is a property of the chart, not a stream, and the
  chart vector is a summary, so all-to-all is the natural choice (same as the
  level-1 encoder inside a window).
* The optional EXT token carries the five external difficulty scalars.  It is a
  single token projected from x_ext, plus a type embedding; the head also gets a
  direct linear skip on x_ext because ext5 alone is a strong signal and a pure
  attention path can fail to route it.  Level 1 is never given ext (out of scope
  for this round).
"""
from __future__ import annotations

import math

import torch
from torch import nn

TYPE_CLS = 0
TYPE_EXT = 1
TYPE_WIN = 2


class WindowPositionalEncoding(nn.Module):
    """Sinusoidal encoding of the 16 s window index (0 .. max_windows-1)."""

    def __init__(self, dim: int, max_windows: int = 32):
        super().__init__()
        if int(dim) <= 0:
            raise ValueError("dim must be positive")
        if int(max_windows) <= 0:
            raise ValueError("max_windows must be positive")
        pe = torch.zeros(int(max_windows), int(dim))
        pos = torch.arange(0, int(max_windows), dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, int(dim), 2, dtype=torch.float32)
                        * (-math.log(10000.0) / int(dim)))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, win_idx: torch.Tensor) -> torch.Tensor:
        if win_idx.numel():
            lo = int(win_idx.min())
            hi = int(win_idx.max())
            if lo < 0 or hi >= self.pe.size(1):
                raise ValueError(
                    "window index out of range [0, %d): min=%d max=%d"
                    % (self.pe.size(1) - 1, lo, hi))
        return self.pe[0][win_idx]


class CrossWindowEncoder(nn.Module):
    """Small pre-norm Transformer over window vectors -> one chart vector.

    Parameters
    ----------
    dim        : level-1 and level-2 width (must match the checkpoint dim)
    layers     : level-2 depth (plan default 2)
    heads      : attention heads (8)
    ff_mult    : FFN width multiplier (4 -> 2048)
    dropout    : dropout inside the level-2 layers
    max_windows: largest window index the positional table must hold
    ext_dim    : width of the external feature vector; 0 disables EXT + skip
    residual   : True -> chart = mean(h) + W_res(CLS) with W_res zero-initialised
                 (mean-anchored level 2, identical to the C/D mean at step 0);
                 False -> chart = CLS (the original plan-B variant)
    """

    def __init__(self, dim: int = 512, layers: int = 2, heads: int = 8,
                 ff_mult: int = 4, dropout: float = 0.1, max_windows: int = 24,
                 ext_dim: int = 0, residual: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.layers = int(layers)
        self.max_windows = int(max_windows)
        self.ext_dim = int(ext_dim)
        self.residual = bool(residual)
        if self.dim % int(heads):
            raise ValueError("dim %d not divisible by heads %d" % (self.dim, heads))
        self.cls = nn.Parameter(torch.zeros(self.dim))
        nn.init.normal_(self.cls, std=0.02)
        self.pos = WindowPositionalEncoding(self.dim, self.max_windows)
        self.type_emb = nn.Embedding(3, self.dim)
        nn.init.normal_(self.type_emb.weight, std=0.02)
        if self.ext_dim > 0:
            self.ext_proj = nn.Sequential(
                nn.Linear(self.ext_dim, self.dim), nn.LayerNorm(self.dim))
            # Zero-init skip: at step 0 the head output equals the no-ext arm,
            # so the ext gain is learned rather than injected as a random bias.
            self.ext_skip = nn.Linear(self.ext_dim, 1)
            nn.init.zeros_(self.ext_skip.weight)
            nn.init.zeros_(self.ext_skip.bias)
        else:
            self.ext_proj = None
            self.ext_skip = None
        if self.residual:
            # Mean-anchored level 2: chart = mean(h) + W_res(CLS) with W_res
            # zero-initialised, so at step 0 this is *exactly* the C/D
            # valid-window mean and any change is the cross-window correction.
            # Motivation: the plain [CLS] variant was measured to produce
            # window representations that are worse than the mean under an
            # optimal linear head, i.e. attention on 24 windows with 13.5k
            # charts throws away the average-difficulty prior.
            self.res_proj = nn.Linear(self.dim, self.dim)
            nn.init.zeros_(self.res_proj.weight)
            nn.init.zeros_(self.res_proj.bias)
        else:
            self.res_proj = None
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=self.dim, nhead=int(heads), dim_feedforward=self.dim * int(ff_mult),
                dropout=float(dropout), activation="gelu", batch_first=True,
                norm_first=True)
            for _ in range(self.layers)
        ])
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, h: torch.Tensor, mask: torch.Tensor, win_idx: torch.Tensor,
                ext: torch.Tensor | None = None):
        """Return (chart_vector, ext_skip) for a padded batch of window vectors.

        h       : (B, W, dim) window vectors, zero-filled where padded
        mask    : (B, W) bool, True for a real window
        win_idx : (B, W) long, physical 16 s window index of each slot
        ext     : (B, ext_dim) float, required iff ext_dim > 0

        The returned chart vector is not normalised; the caller applies L2 before
        the ChartHead, exactly as in the mean-pooled arms.  ext_skip is None when
        ext_dim == 0.
        """
        if h.dim() != 3 or h.size(2) != self.dim:
            raise ValueError("h must be (B, W, %d), got %s" % (self.dim, tuple(h.shape)))
        b, w, _ = h.shape
        if w < 1:
            raise ValueError("need at least one window slot")
        if mask.shape != (b, w) or win_idx.shape != (b, w):
            raise ValueError("mask/win_idx must be (B, W) matching h")
        if self.ext_dim > 0 and ext is None:
            raise ValueError("ext_dim=%d but ext is None" % self.ext_dim)
        if self.ext_dim == 0 and ext is not None:
            raise ValueError("ext given but ext_dim == 0")

        mask = mask.to(torch.bool)
        # Padded / empty slots are masked out of attention, but a NaN or inf in a
        # masked slot still turns into 0 * NaN inside the attention matmul, so
        # neutralise the values themselves as well.
        h = torch.where(mask.unsqueeze(-1), h, torch.zeros_like(h))
        if not bool(mask.any(dim=1).all()):
            # A chart whose every window is empty (no parseable notes) would have
            # only CLS/EXT as keys.  That is not NaN, but it also throws away the
            # per-chart identity, so keep the first slot as the fallback key.
            fixed = mask.clone()
            fixed[~mask.any(dim=1), 0] = True
            mask = fixed

        device = h.device
        ones = torch.ones(b, 1, dtype=torch.bool, device=device)
        parts = [self.cls.view(1, 1, self.dim).expand(b, 1, self.dim)]
        keys = [ones]
        types = [torch.full((b, 1), TYPE_CLS, dtype=torch.long, device=device)]
        if self.ext_proj is not None:
            parts.append(self.ext_proj(ext.float()).unsqueeze(1))
            keys.append(ones)
            types.append(torch.full((b, 1), TYPE_EXT, dtype=torch.long, device=device))
        parts.append(h + self.pos(win_idx).to(dtype=h.dtype))
        keys.append(mask)
        types.append(torch.full((b, w), TYPE_WIN, dtype=torch.long, device=device))

        x = torch.cat(parts, dim=1)
        x = x + self.type_emb(torch.cat(types, dim=1)).to(dtype=x.dtype)
        key_padding_mask = ~torch.cat(keys, dim=1)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)
        chart = x[:, 0]
        if self.res_proj is not None:
            w = mask.to(h.dtype).unsqueeze(-1)
            mean_vec = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            chart = mean_vec + self.res_proj(chart)
        skip = self.ext_skip(ext.float()).squeeze(-1) if self.ext_skip is not None else None
        return chart, skip

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())