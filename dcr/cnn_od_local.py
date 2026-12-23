"""Global, chart-dependent and local OD readouts on a frozen 50 Hz CNN."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dcr.cnn_history import square_threshold


class SensitivityHead(nn.Module):
    """A uses one slope, B fixes baseline token weights, C recomputes them.

    D and E replace the OD term in A and C with a continuous four-slope
    function anchored at z=0. At each knot the derivative is right-sided.
    Project alpha onto the nonnegative half-line after each optimizer update.
    The inputs h and r are frozen CNN outputs. z is standardized chart OD.
    """

    def __init__(self, arm: str, alpha: float):
        super().__init__()
        if arm not in ("A", "B", "C", "D", "E") or not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Expected arm A/B/C/D/E and finite nonnegative initial alpha")
        self.arm = arm
        self.alpha = nn.Parameter(torch.full((4,) if arm in ("D", "E") else (), alpha, dtype=torch.float32))
        if arm in ("B", "C", "E"):
            self.v = nn.Parameter(torch.zeros(96, dtype=torch.float32))

    def _piecewise(self, z: Tensor) -> tuple[Tensor, Tensor]:
        # Outside [-1,1], intercepts enforce continuity while preserving exact
        # linear initialization. In particular f(z<-1) = a0*(z+1) - a1.
        a0, a1, a2, a3 = self.alpha.unbind()
        slope = torch.where(z < -1, a0, torch.where(z < 0, a1, torch.where(z < 1, a2, a3)))
        intercept = torch.where(z < -1, a0 - a1, torch.where(z < 1, 0., a2 - a3))
        return z * slope + intercept, slope

    def forward(self, h: Tensor, r: Tensor, p: Tensor, z: Tensor, *, return_details: bool = False):
        if r.ndim != 2 or h.shape != (*r.shape, 96) or p.shape != r.shape or z.shape != (r.size(0),):
            raise ValueError("Expected h[B,T,96], r[B,T], p[B,T] and z[B]")
        with torch.autocast(device_type=r.device.type, enabled=False):
            r, p, z = r.detach().float(), p.float(), z.float()
            # The pool is translation-equivariant. Keep the uniform shift outside
            # to reproduce the existing linear head bit for bit when v is zero.
            if self.arm in ("D", "E"):
                shift, slope = self._piecewise(z)
            else:
                shift, slope = self.alpha * z, self.alpha.expand_as(z)
            if self.arm not in ("C", "E") or return_details:
                d0, w0 = square_threshold(r, p, delta=.16)
            if self.arm in ("A", "D"):
                score, w = d0 + shift, w0
                s = slope[:, None].expand_as(r)
            else:
                features = F.layer_norm(h.detach().float(), (96,))
                gate = torch.tanh(features @ self.v)
                if self.arm == "B":
                    offset = self.alpha * gate
                    score, w = d0 + shift + z * (w0 * offset).sum(-1), w0
                else:
                    local, w = square_threshold(r + shift[:, None] * gate, p, delta=.16)
                    score = local + shift
                if return_details:
                    s = slope[:, None] * (1 + gate)
            if return_details:
                return score, dict(s=s, w0=w0, w=w, d0=d0)
            return score
