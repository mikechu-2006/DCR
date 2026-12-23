"""Single-pass C2-equivariant SV35 backbones.

Reflection exchanges the two halves of every hidden vector. The input transform
instead reverses each of the three four-lane groups, and the final scalar is
invariant. Only one representative of each weight orbit enters the optimizer.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from scripts.cnn_sv35_train import NoSV


class _C2Layer(nn.Module):
    """Expand compact parameters into standard dense operators on demand."""

    def __init__(self, layer, *, stem=False, readout=False, qkv=False):
        super().__init__()
        self.stem, self.readout = stem, readout
        self.groups_out = 3 if qkv else 1
        if isinstance(layer, nn.Conv1d):
            if layer.groups != 1 or layer.padding_mode != "zeros":
                raise ValueError("Expected a dense zero-padded Conv1d")
            self.stride, self.padding, self.dilation = layer.stride, layer.padding, layer.dilation
            self.kernel_size, self.groups = layer.kernel_size, layer.groups
            self.in_channels, self.out_channels = layer.in_channels, layer.out_channels
        elif isinstance(layer, nn.LayerNorm):
            self.normalized_shape, self.eps = layer.normalized_shape, layer.eps
        elif isinstance(layer, nn.Linear):
            self.in_features, self.out_features = layer.in_features, layer.out_features
        else:
            raise TypeError(type(layer))
        if stem:
            self.register_buffer(
                "lanes", torch.tensor([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 12, 13, 14],
                                      device=layer.weight.device), persistent=False)
        # Preserve .bias suffixes and .norm. segments used by optimizer_for.
        self.tied = nn.Module()
        self.tied.weight = self._compact(layer.weight)
        self.tied.bias = self._compact(layer.bias)

    def _compact(self, p):
        x = p.detach()
        if self.readout:  # one invariant output, including its scalar bias
            half = x[:, :x.size(1) // 2] if x.ndim == 2 else x
        else:
            # Split the output axis of Q, K and V independently. In each
            # group, heads 0 and 1 map to 2 and 3 with unchanged RoPE axes.
            if x.size(0) % (2 * self.groups_out):
                raise ValueError("Expected paired output channels")
            half = x.unflatten(0, (self.groups_out, 2, -1))[:, 0].flatten(0, 1)
        return nn.Parameter(half.clone(), requires_grad=p.requires_grad)

    def _expand(self, half):
        if self.readout:
            return torch.cat((half, half), 1) if half.ndim == 2 else half
        if half.ndim == 1:  # LayerNorm affine parameters and all biases
            other = half
        elif self.stem:
            other = half.index_select(1, self.lanes)
        else:
            other = half.roll(half.size(1) // 2, dims=1)
        if self.groups_out == 1:
            return torch.cat((half, other), 0)
        return torch.cat([x.unflatten(0, (3, -1)) for x in (half, other)], 1).flatten(0, 1)

    @property
    def weight(self):
        return self._expand(self.tied.weight)

    @property
    def bias(self):
        return self._expand(self.tied.bias)

    def forward(self, x):
        if hasattr(self, "stride"):
            return F.conv1d(x, self.weight, self.bias, self.stride, self.padding, self.dilation)
        if hasattr(self, "normalized_shape"):
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return F.linear(x, self.weight, self.bias)


def tie_module(model):
    """Bind an initialized NoSV in place, before creating its optimizer."""
    if model.arm not in ("S", "M", "H60") or isinstance(model.local.conv1, _C2Layer):
        raise ValueError("Expected an untied S, M or H60 without raw bypass")
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, (nn.Conv1d, nn.Linear, nn.LayerNorm)):
            continue
        parent, key = name.rsplit(".", 1)
        module = _C2Layer(layer, stem=name == "local.conv1", readout=name == "local.head",
                          qkv=name == "attention.qkv")
        setattr(model.get_submodule(parent), key, module.train(layer.training))
    return model


class C2NoSV(NoSV):
    """One raster per chart, with the original S, M or H60 forward pass."""

    def __init__(self, arm, seed, stats):
        super().__init__(arm, seed, stats)
        tie_module(self)
