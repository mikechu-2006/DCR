"""Re-encode each training chart at one joint, deterministic 0..19 ms offset."""

from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np
import torch

from dcr.beatsaber_charts import _pack
from scripts.beatsaber_njs_train import NJSCharts


def phase_ms(seed, step, chart):
    """As in mania, offsets depend on seed, optimizer step and chart, not batch order."""
    key = f"{seed}/{step}/{chart}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % 20


def walls_at(walls, shift):
    """Union overlapping half-open wall spans on each visible cell."""
    spans = {}
    edges = np.ceil((walls[:, :2] + shift) * 100 - 1e-8).astype(np.int64)
    for (start, stop), ch in zip(edges, walls[:, 2]):
        if stop > start:
            spans.setdefault(int(ch), []).append((start, stop))
    for ch, pieces in spans.items():
        last = 0
        for a, b in sorted(pieces):
            if b > last:
                yield np.arange(max(a, last), b) * 128 + ch
                last = b


def encode_phase(data, chart, ms):
    if not 0 <= ms < 20 or not 0 <= chart < len(data["ptr"]) - 1:
        raise ValueError("Invalid chart or phase")
    shift = ms / 1000.0

    def section(key):
        return slice(*data[key][chart : chart + 2])

    raw = section("ptr")
    walls = data["walls"][section("wall_ptr")]
    frame, channel, values = _pack(
        data["times"][raw] + shift,
        data["channels"][raw].astype(np.int64),
        data["values"][raw],
        list(walls_at(walls, shift)),
    )
    notes = data["note_times"][section("note_ptr")] + shift
    events = np.floor(notes * 100 + 0.5 + 1e-9).astype(np.int32) // 2
    length = (int(frame[-1]) // 2 + 1) * 2
    if not len(events) or events.max() >= length // 2 or frame[0] < 0:
        raise ValueError("Invalid shifted scoring extent")
    return length, frame * 128 + channel, values, events


class PhaseCharts(NJSCharts):
    """Cache sparse CPU rasters lazily. Frozen validation always uses the original data."""

    def __init__(self, path, device, n_train):
        super().__init__(path, device, n_train)
        self.n_train = n_train
        with np.load(path / "phase_events.npz", allow_pickle=False) as z:
            self.raw = dict(z)
        for key, col in (
            ("ptr", "times"),
            ("note_ptr", "note_times"),
            ("wall_ptr", "walls"),
        ):
            ptr = self.raw[key]
            if (
                len(ptr) != n_train + 1
                or ptr[0] != 0
                or ptr[-1] != len(self.raw[col])
                or np.any(np.diff(ptr) < 0)
            ):
                raise ValueError("Unmatched chart offsets")
        self.cached = lru_cache(maxsize=20 * n_train)(
            lambda i, m: encode_phase(self.raw, i, m)
        )
        self.active = None

    def train_predict(self, model, ids, use_u, max_frames, seed, step):
        # One chart per update even when it participates in multiple pairs.
        if self.active is not None or not np.all((0 <= ids) & (ids < self.n_train)):
            raise ValueError("Expected only training charts")
        original = self.length[ids].copy()
        rows = {int(i): self.cached(int(i), phase_ms(seed, step, int(i))) for i in ids}
        self.active = rows
        try:
            self.length[ids] = [rows[i][0] for i in ids]
            return super().predict(model, ids, use_u, max_frames)
        finally:
            self.active = None
            self.length[ids] = original

    def batch(self, ids):
        if self.active is None:
            return super().batch(ids)
        samples = [self.active[i] for i in ids]
        lengths = self.length[ids]
        t = int((lengths.max() + 127) // 128 * 128)

        def gather(k, stride):
            packed = np.concatenate(
                [row[k] + j * stride for j, row in enumerate(samples)]
            )
            return torch.as_tensor(packed, dtype=torch.long, device=self.device)

        loc = gather(1, 128 * t)
        values = torch.as_tensor(
            np.concatenate([row[2] for row in samples]), device=self.device
        )
        x = torch.zeros(len(ids) * t * 128, device=self.device)
        x.index_put_((loc,), values)
        events = gather(3, t // 2)
        mass = torch.zeros(len(ids) * (t // 2), device=self.device)
        mass.index_add_(0, events, torch.ones_like(events, dtype=torch.float32))
        return (
            x.view(len(ids), t, 128).transpose(1, 2).contiguous(),
            mass.view(len(ids), -1),
            torch.as_tensor(lengths, device=self.device),
            self.z.index_select(
                0, torch.as_tensor(ids, device=self.device, dtype=torch.long)
            ),
        )
