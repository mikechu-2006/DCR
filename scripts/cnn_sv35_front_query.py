"""Query-decoder readout after the S24 front attention.

The original per-position square-threshold difficulty, OD term and chart-level
``u`` head stay in place.  A small set of learnable queries cross-attends to
the post-attention sequence and adds a zero-initialised chart-level residual.
The query decoder is deliberately non-causal: chart difficulty is a global
function of the chart, not an autoregressive prediction target.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front as front  # noqa: E402
from scripts import cnn_sv35_front_candidates as candidates  # noqa: E402
from dcr.cnn_history import square_threshold  # noqa: E402
from dcr.cnn_rf import SCALE  # noqa: E402

QUERY_COUNT = 1
QUERY_HEADS = 4
QUERY_FFN = 192
QUERY_HIDDEN = 96
QUERY_SEED_OFFSET = 3
MASK_MODE = "note"

STRUCTURES = ("A2-160-P0-Q", "C640-Q")
BASE = {"A2-160-P0-Q": "A2-160-P0", "C640-Q": "C640"}


class QueryReadout(nn.Module):
    """One bidirectional cross-attention block from learned queries to tokens."""

    def __init__(self, dim: int = 96, count: int = QUERY_COUNT,
                 heads: int = QUERY_HEADS, ffn: int = QUERY_FFN,
                 hidden: int = QUERY_HIDDEN):
        super().__init__()
        if dim % heads:
            raise ValueError("model width must be divisible by the number of heads")
        self.dim, self.count, self.heads = dim, count, heads
        self.head_dim = dim // heads
        self.query = nn.Parameter(torch.empty(count, dim))
        nn.init.normal_(self.query, std=0.02)
        self.norm_h = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        # The chart-level residual starts at exactly zero.
        with torch.no_grad():
            self.head[-1].weight.zero_()
            self.head[-1].bias.zero_()

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return one scalar residual per chart; mask marks visible tokens."""
        batch, steps, dim = h.shape
        if dim != self.dim or mask.shape != (batch, steps) or mask.dtype != torch.bool:
            raise ValueError("Expected h [B,T,D] and a boolean [B,T] token mask")
        if steps == 0:
            return h.new_zeros(batch)
        has = mask.any(dim=1)
        keys = mask
        if not bool(has.all()):
            keys = mask.clone()
            keys[~has] = False
            keys[~has, 0] = True

        hn = self.norm_h(h)
        kv = self.kv(hn).view(batch, steps, 2, self.heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        x = self.norm_q(self.query).unsqueeze(0).expand(batch, -1, -1)
        q = self.q(x).view(batch, self.count, self.heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keys[:, None, None, :])
        x = x + self.out(a.transpose(1, 2).reshape(batch, self.count, self.dim))
        x = x + self.ffn(x)
        out = self.head(x.mean(dim=1)).squeeze(-1)
        return out * has.to(out.dtype)


class QueryFront(front.Front):
    """A no-post S24 front with the query readout after attention."""

    def __init__(self, arm, seed, stats, *, name):
        far, near = candidates.PLANS[name]
        super().__init__(arm, seed, stats, name='P0' if len(far) == 6 else 'S8')
        self.dilations = far
        for i, (block, d) in enumerate(zip(self.local.blocks, far, strict=True)):
            block.temporal.padding = block.temporal.dilation = (d,)
            if near and i >= len(far) - 2:
                block.temporal = candidates.MultiRate(block.temporal, (d, *near))
        self.structure = name
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + QUERY_SEED_OFFSET)
            self.query_readout = QueryReadout()

    def forward(self, x, od, p, lengths, *, return_details=False, local_features=None):
        if local_features is not None or x.ndim != 3 or x.size(1) != 20:
            raise ValueError('Expected 20-channel chart inputs')
        batch, _, frames = x.shape
        if (od.shape != (batch,) or lengths.shape != (batch,) or frames % 2
                or p.shape != (batch, frames // 2)):
            raise ValueError('Invalid chart shapes')
        # Match NoSV. The last three local channels (two SV, one OD) stay zero.
        cnn = torch.cat((x[:, :12], x.new_zeros(batch, 3, frames)), dim=1)
        local = self.local
        valid = torch.arange(frames, device=x.device)[None, None, :] < lengths[:, None, None]
        h = F.gelu(local.conv1(cnn * valid)) * valid
        h = F.gelu(local.conv2(h)) * valid
        h = F.gelu(local.conv3(h)).transpose(1, 2).contiguous()
        valid = valid[:, :, ::2].transpose(1, 2)
        h = local.norm(h).to(h.dtype) * valid
        for block in local.blocks:
            h = block(h, valid)
        query = None
        if self.attention is not None:
            assert not self.attention.use_raw
            h = self.attention(h, x, lengths)
            if MASK_MODE == 'note':
                mask = (p > 0) & valid[..., 0]
            elif MASK_MODE == 'valid':
                mask = valid[..., 0]
            else:
                raise ValueError(f'Unknown query mask {MASK_MODE!r}')
            query = self.query_readout(h, mask).float()
        r = local.head(h).squeeze(-1) * valid.squeeze(-1)
        if r.dtype in (torch.bfloat16, torch.float16):
            r = r.float()
        score, weight = square_threshold(r, p, delta=SCALE**2)
        shift = self.od_slope * od.to(score)
        if query is not None:
            score = score + query
        score = score + shift
        info = dict(r=r, w=weight, shift=shift)
        if query is not None:
            info['query'] = query
        return (score, info) if return_details else score


def build(arm, seed, stats, name):
    if name not in BASE:
        raise ValueError(f'Unknown query structure {name!r}')
    return QueryFront(arm, seed, stats, name=BASE[name])
