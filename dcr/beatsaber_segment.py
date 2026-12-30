"""Whole-chart context, shared H60 weights, independent per-window readout."""

import numpy as np
import torch
from torch.nn import functional as F

from dcr.beatsaber_phase import PhaseCharts, phase_ms
from dcr.cnn_history import square_threshold


def read_windows(model, batch, owner, positions, weights, use_u):
    """Encode once per chart and gather ordinary notes from original half-open windows.

    owner maps each window to a chart in this subbatch. Each note contributes
    one unit even when two notes share a token. Position padding has zero mass.
    """
    x, _, lengths, njs = batch
    valid = torch.arange(x.size(2), device=x.device)[None, :] < lengths[:, None]
    mask = valid[:, None, :]
    x = torch.cat((x, njs[:, None, None].expand(-1, 1, x.size(2))), dim=1).masked_fill_(
        ~mask, 0
    )
    h = F.gelu(model.conv1(x)) * mask
    h = F.gelu(model.conv2(h)) * mask
    h = F.gelu(model.conv3(h)).transpose(1, 2).contiguous()
    mask = valid[:, ::2, None]
    h = model.norm(h).to(h.dtype) * mask
    for i, block in enumerate(model.blocks):
        if i == 6:
            h = model.attention(h, x, lengths)
        h = block(h, mask)
    r = model.head(h).squeeze(-1).float()
    root, _ = square_threshold(r[owner[:, None], positions], weights, delta=0.4**2)
    d = root + model.njs_slope * njs[owner]
    if use_u:
        with torch.autocast(x.device.type, enabled=False):
            p = weights / weights.sum(1, keepdim=True)
            local = h[owner[:, None], positions].float()
            mean = torch.bmm(p.unsqueeze(1), local).squeeze(1)
            u = 0.7 * model.u_head(F.layer_norm(mean, (96,))).squeeze(1).tanh()
    else:
        u = torch.zeros_like(d)
    return torch.stack((d, u), 1)


class SegmentCharts(PhaseCharts):
    def __init__(self, path, device, n_train):
        super().__init__(path, device, n_train)
        with np.load(path / "segments.npz", allow_pickle=False) as z:
            self.parents = z["parent"]
            ptr = z["ptr"]
            self.groups = np.split(z["member"], ptr[1:-1])
            if (
                len(ptr) != len(self.parents) + 1
                or ptr[0] != 0
                or ptr[-1] != len(z["member"])
                or np.any(np.diff(ptr) < 20)
                or self.parents.min() < 0
                or self.parents.max() >= n_train
            ):
                raise ValueError("Invalid segment table")
            parent = np.repeat(self.parents, np.diff(ptr))
            idx = self.raw["note_ptr"][parent] + z["member"]
            t = self.raw["note_times"][idx]
            if (
                np.any(z["member"] < 0)
                or np.any(idx >= self.raw["note_ptr"][parent + 1])
                or not np.array_equal(
                    (t // 20) * 20, np.repeat(z["start"], np.diff(ptr))
                )
            ):
                raise ValueError("Wrong original note times")

    def train_predict(self, model, ids, use_u, max_frames, seed, step):
        if self.active is not None or ids.min() < 0 or ids.max() >= len(self.parents):
            raise ValueError("Unexpected window indices")
        parent = self.parents[ids]
        charts = np.unique(parent)
        rows = {
            int(k): self.cached(int(k), phase_ms(seed, step, int(k))) for k in charts
        }
        sorted_charts = sorted(rows, key=lambda k: rows[k][0], reverse=True)
        self.active = rows
        lengths = self.length[charts].copy()
        results = []
        order = []
        try:
            self.length[charts] = [rows[k][0] for k in charts]
            start = 0
            while start < len(charts):
                count = max(1, max_frames // rows[sorted_charts[start]][0])
                group = np.array(sorted_charts[start : start + count])
                start += count
                lookup = {k: j for j, k in enumerate(group)}
                take = [j for j, k in enumerate(parent) if k in lookup]
                order.extend(take)
                owner = [lookup[parent[j]] for j in take]
                shifted = [rows[parent[j]][3][self.groups[ids[j]]] for j in take]
                pos = np.zeros((len(take), max(map(len, shifted))), dtype=np.int64)
                mask = np.zeros(pos.shape, dtype=np.float32)
                for j, indices in enumerate(shifted):
                    pos[j, : len(indices)] = indices
                    mask[j, : len(indices)] = 1
                args = [
                    torch.as_tensor(v, device=self.device) for v in (owner, pos, mask)
                ]
                with torch.autocast(
                    self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    results.append(read_windows(model, self.batch(group), *args, use_u))
            return torch.cat(results)[
                torch.as_tensor(np.argsort(order), device=self.device)
            ]
        finally:
            self.active = None
            self.length[charts] = lengths
