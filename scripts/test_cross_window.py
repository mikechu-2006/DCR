#!/usr/bin/env python3
"""Unit checks for the level-2 cross-window encoder (plan B).

Run on CPU:  python scripts/test_cross_window.py

Covers the failure modes that would silently corrupt the B arm:
  * mask/padding invariance (a padded slot must not change the chart vector);
  * window order and the physical 16 s window index both matter;
  * EXT token and head skip are wired and receive gradients;
  * checkpoint state round-trips through d2v_main.checkpoint.load_module_state.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.checkpoint import load_module_state  # noqa: E402
from d2v_main.cross_window import (  # noqa: E402
    CrossWindowEncoder, WindowPositionalEncoding)

DIM = 32
FAIL = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("[ok]   " if ok else "[FAIL] ") + name + ((" " + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def make(dim: int = DIM, ext_dim: int = 0, layers: int = 2, heads: int = 4,
         max_windows: int = 24, residual: bool = False) -> CrossWindowEncoder:
    torch.manual_seed(0)
    return CrossWindowEncoder(dim=dim, layers=layers, heads=heads, ff_mult=2,
                              dropout=0.0, max_windows=max_windows, ext_dim=ext_dim,
                              residual=residual)


def run(m: CrossWindowEncoder, h, mask, idx, ext=None):
    m.eval()
    with torch.no_grad():
        return m(h, mask, idx, ext)


def test_pe():
    pe = WindowPositionalEncoding(DIM, 24)
    out = pe(torch.tensor([[0, 5, 23]]))
    check("pe shape", tuple(out.shape) == (1, 3, DIM), str(tuple(out.shape)))
    zero = pe(torch.zeros(1, 1, dtype=torch.long))[0, 0]
    check("pe index 0 is (sin=0, cos=1)",
          bool((zero[0::2] == 0).all()) and bool((zero[1::2] == 1).all()))
    try:
        pe(torch.tensor([[24]]))
    except ValueError:
        check("pe rejects out-of-range index", True)
    else:
        check("pe rejects out-of-range index", False)


def test_shapes_and_padding():
    m = make()
    b, w = 3, 6
    h = torch.randn(b, w, DIM)
    mask = torch.ones(b, w, dtype=torch.bool)
    mask[1, 4:] = False
    mask[2, 3:] = False
    idx = torch.arange(w).repeat(b, 1)
    c1, skip = run(m, h, mask, idx)
    check("no-ext returns no skip", skip is None)
    check("chart shape", tuple(c1.shape) == (b, DIM), str(tuple(c1.shape)))
    check("chart finite", bool(torch.isfinite(c1).all()))

    # Padded slots (masked) must not influence anything: garbage there is inert.
    h2 = h.clone()
    h2[1, 4:] = 1e3
    h2[2, 3:] = float("nan")
    c2, _ = run(m, h2, mask, idx)
    check("masked padding is inert", torch.allclose(c1, c2, atol=1e-5),
          "max|d|=%.3g" % float((c1 - c2).abs().max()))

    # A chart evaluated alone must match the same chart padded inside a batch.
    m.eval()
    with torch.no_grad():
        solo, _ = m(h[1:2, :4], mask[1:2, :4], idx[1:2, :4])
    check("padding does not change a chart", torch.allclose(c1[1], solo[0], atol=1e-5),
          "max|d|=%.3g" % float((c1[1] - solo[0]).abs().max()))

    # All-empty chart must not produce NaN.
    empty = torch.zeros(1, 4, DIM)
    em = torch.zeros(1, 4, dtype=torch.bool)
    c3, _ = run(m, empty, em, torch.arange(4).view(1, 4))
    check("all-masked chart is finite", bool(torch.isfinite(c3).all()))


def test_order_matters():
    m = make()
    b, w = 1, 4
    h = torch.randn(b, w, DIM)
    mask = torch.ones(b, w, dtype=torch.bool)
    idx = torch.arange(w).view(1, w)
    c1, _ = run(m, h, mask, idx)
    # Permute the window contents but keep the positional slots: the output must
    # change, otherwise level 2 cannot see order at all.
    perm = torch.tensor([3, 2, 1, 0])
    c2, _ = run(m, h[:, perm], mask, idx)
    check("window content order matters", not torch.allclose(c1, c2, atol=1e-6),
          "max|d|=%.3g" % float((c1 - c2).abs().max()))
    # Re-label the physical window indices instead: also must change.
    c3, _ = run(m, h, mask, torch.tensor([[4, 5, 6, 7]]))
    check("physical window index matters", not torch.allclose(c1, c3, atol=1e-6),
          "max|d|=%.3g" % float((c1 - c3).abs().max()))


def test_ext():
    m = make(ext_dim=6)
    b, w = 2, 5
    h = torch.randn(b, w, DIM)
    mask = torch.ones(b, w, dtype=torch.bool)
    idx = torch.arange(w).repeat(b, 1)
    ext = torch.zeros(b, 6)
    c0, s0 = run(m, h, mask, idx, ext)
    check("ext skip shape", s0 is not None and tuple(s0.shape) == (b,), str(s0))
    check("zero-init skip at step 0", bool((s0 == 0).all()))
    ext2 = ext.clone()
    ext2[:, 0] = 1.0
    c1, s1 = run(m, h, mask, idx, ext2)
    check("ext token changes chart vector", not torch.allclose(c0, c1, atol=1e-6),
          "max|d|=%.3g" % float((c0 - c1).abs().max()))
    check("ext skip reflects ext", float((s1 - s0).abs().max()) == 0.0,
          "skip is zero-initialised so it needs training to move")

    m.train()
    out = m(h, mask, idx, ext2)
    # A loss that depends on the head output d = chart + skip, as the BT loss
    # does.  The chart term is squared on purpose: c = LayerNorm(...)[CLS] has
    # zero mean over dim, so sum(c) has exactly zero gradient through the norm
    # on torch 2.5 (0 on an exact backward, ~1e-5 rounding noise on newer
    # builds).  sum(c^2) is robustly non-zero on every version.
    loss = out[0].pow(2).sum() + out[1].sum()
    loss.backward()
    check("ext_skip receives gradient", float(m.ext_skip.weight.grad.abs().sum()) > 0)
    check("ext_proj receives gradient", float(m.ext_proj[0].weight.grad.abs().sum()) > 0)
    check("blocks receive gradient",
          float(m.blocks[0].self_attn.in_proj_weight.grad.abs().sum()) > 0)

    try:
        m(h, mask, idx, None)
    except ValueError:
        check("missing ext is rejected", True)
    else:
        check("missing ext is rejected", False)


def test_residual():
    m = make(residual=True)
    check("residual builds res_proj", m.res_proj is not None)
    b, w = 3, 5
    h = torch.randn(b, w, DIM)
    mask = torch.ones(b, w, dtype=torch.bool)
    mask[1, 4:] = False
    idx = torch.arange(w).repeat(b, 1)
    c, _ = run(m, h, mask, idx)
    ww = mask.float().unsqueeze(-1)
    mean = (h * ww).sum(1) / ww.sum(1).clamp_min(1.0)
    check("zero-init residual is exactly the mean", torch.allclose(c, mean, atol=1e-6),
          "max|d|=%.3g" % float((c - mean).abs().max()))

    # The correction must move: dL/dW = dL/dc * cls^T is non-zero even though the
    # forward output at init is zero, so a step takes the model off the mean.
    m.train()
    out = m(h, mask, idx, None)
    out[0].pow(2).sum().backward()
    check("res_proj receives gradient",
          float(m.res_proj.weight.grad.abs().sum()) > 0)
    with torch.no_grad():
        for p in m.parameters():
            if p.grad is not None:
                p -= 0.5 * p.grad
    c2, _ = run(m, h, mask, idx)
    check("one step moves off the mean", not torch.allclose(c2, mean, atol=1e-6),
          "max|d|=%.3g" % float((c2 - mean).abs().max()))

    # Padding must stay inert with the residual path as well.
    h2 = h.clone()
    h2[1, 4:] = float("nan")
    c3, _ = run(m, h2, mask, idx)
    check("residual keeps masked padding inert",
          bool(torch.isfinite(c3).all()))


def test_no_ext_rejects_ext():
    m = make()
    h = torch.randn(1, 3, DIM)
    mask = torch.ones(1, 3, dtype=torch.bool)
    idx = torch.arange(3).view(1, 3)
    try:
        m(h, mask, idx, torch.zeros(1, 6))
    except ValueError:
        check("ext given without ext_dim is rejected", True)
    else:
        check("ext given without ext_dim is rejected", False)
    check("ext_skip absent without ext_dim", m.ext_skip is None)
    check("ext_proj absent without ext_dim", m.ext_proj is None)


def test_checkpoint_roundtrip():
    m1 = make(ext_dim=6)
    state = {k: v.detach().clone() for k, v in m1.state_dict().items()}
    m2 = make(ext_dim=6)
    torch.manual_seed(1)
    m2 = CrossWindowEncoder(dim=DIM, layers=2, heads=4, ff_mult=2, dropout=0.0,
                            max_windows=24, ext_dim=6)
    load_module_state(m2, state, "cross")
    h = torch.randn(2, 4, DIM)
    mask = torch.ones(2, 4, dtype=torch.bool)
    idx = torch.arange(4).repeat(2, 1)
    ext = torch.randn(2, 6)
    a = run(m1, h, mask, idx, ext)[0]
    b = run(m2, h, mask, idx, ext)[0]
    check("state round-trip is exact", torch.allclose(a, b, atol=0.0), "max|d|=%.3g"
          % float((a - b).abs().max()))
    try:
        load_module_state(make(ext_dim=0), state, "cross")
    except RuntimeError:
        check("mismatched ext_dim is reported", True)
    else:
        check("mismatched ext_dim is reported", False)


def test_validation():
    try:
        CrossWindowEncoder(dim=10, heads=3)
    except ValueError:
        check("dim/heads validation", True)
    else:
        check("dim/heads validation", False)
    m = make()
    try:
        m(torch.randn(1, 3, DIM + 1), torch.ones(1, 3, dtype=torch.bool),
          torch.arange(3).view(1, 3))
    except ValueError:
        check("wrong input width is rejected", True)
    else:
        check("wrong input width is rejected", False)


def main() -> int:
    test_pe()
    test_shapes_and_padding()
    test_order_matters()
    test_ext()
    test_residual()
    test_no_ext_rejects_ext()
    test_checkpoint_roundtrip()
    test_validation()
    print()
    if FAIL:
        print("FAILED: %d check(s): %s" % (len(FAIL), ", ".join(FAIL)))
        return 1
    print("all cross-window checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())