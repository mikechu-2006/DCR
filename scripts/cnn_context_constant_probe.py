"""Post hoc constant-gain intervention on the frozen G60, P4 validation only.

A seeded chart sample limits local CPU cost. Preserve the ineligible prefix.
The mean gain uses no labels. Report chart-score effects, not validation NLL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_train as exp  # noqa: E402

ROOT = exp.data.RUN_DIR / "context"


def score(model, d, z, gain, p, lengths):
    shifted = F.gelu(z * (1 + gain.unsqueeze(2))) - F.gelu(z)
    update = model.up(shifted.flatten(1, 2))
    valid = 2 * torch.arange(d.size(1))[None, :] < lengths[:, None]
    change = F.linear(update, model.local.head.weight).squeeze(-1) * valid
    return exp.square_threshold(d + change, p, delta=model.scale**2)[0]


@torch.inference_mode()
def probe(cache, ids, seed):
    folder = ROOT / str(seed) / "G"
    row = json.loads((folder / "result.json").read_text())
    checkpoint = folder / "final.pt"
    if (exp.train.digest(checkpoint) != row["checkpoint_sha256"] or row["seed"] != seed
            or row["arm"] != "G" or row["cache_sha256"] != exp.train.digest(cache.directory / "index.json")
            or row["context_code_sha256"] != exp.train.digest(exp.ROOT / "dcr/cnn_context.py")):
        raise ValueError("Unmatched weights, code or cache")
    m = exp.Branch("G")
    m.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
    m.eval()
    buffers = []
    total = torch.zeros(32, dtype=torch.float64)
    weight = 0.
    for group in exp.train.groups(ids, cache.frames, 160000):
        x, raw, p, lengths = cache.batch(group)
        y, info = m(x, raw, p, lengths, return_details=True)
        h, d, c = info["h"], info["d"], info["m"]
        dummy = m.history(torch.zeros_like(h), raw, lengths)
        torch.testing.assert_close(c, dummy, rtol=0, atol=0)
        active = torch.arange(c.size(1))[None, :] * 20
        keep = (active >= 700) & (active < lengths[:, None])
        gain = torch.tanh(m.gain(c))
        if torch.count_nonzero(gain[~keep]):
            raise ValueError("Gain on prefix or padding")
        z = m.project(h).unflatten(1, (-1, 10))
        torch.testing.assert_close(score(m, d, z, gain, p, lengths), y, rtol=0, atol=1e-6)
        counts = p.unflatten(1, (-1, 10)).sum(2) * keep
        total += (gain.double()*counts[..., None]).sum((0, 1))
        weight += counts.sum().item()
        buffers.append((d, z, keep, p, lengths, y))
    mean = (total/weight).float()
    changed, removed = [], []
    for d, z, keep, p, lengths, y in buffers:
        const = mean * keep[..., None]
        changed.append(score(m, d, z, const, p, lengths) - y)
        removed.append(exp.square_threshold(d, p, delta=m.scale**2)[0] - y)

    def metrics(values):
        v = torch.cat(values).double().abs()
        return dict(mean_abs=v.mean().item(), rms=v.square().mean().sqrt().item(),
                    p95_abs=v.quantile(.95).item(), max_abs=v.max().item())

    return dict(checkpoint_sha256=row["checkpoint_sha256"], constant=metrics(changed), remove=metrics(removed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=128)
    args = parser.parse_args()
    features = ROOT.parent / "val_features.csv"
    meta = json.loads((ROOT / "summary.json").read_text())
    if exp.train.digest(features) != meta["common"]["val_features_sha256"] or meta["split"] != "val":
        raise ValueError("Unrecognized validation ID list")
    ids = pd.read_csv(features).beatmap_id.to_numpy()
    selected = np.random.default_rng(20261214).choice(ids, args.sample, replace=False).tolist()
    cache = exp.data.ChartCache(exp.data.CACHE_DIR)
    result = dict(split="val", precision="fp32", ids=selected, threshold=.1, by_seed={})
    for seed in meta["seeds"]:
        out = result["by_seed"][seed] = probe(cache, selected, seed)
        print(seed, out, flush=True)
    exp.train.dump(ROOT / f"constant_probe_{args.sample}.json", result)


if __name__ == "__main__":
    main()
