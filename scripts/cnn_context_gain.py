"""Describe the frozen G60 gain on P4 validation, without using outcomes or scoring charts.

A fixed initial query makes this branch independent of the 50 Hz local features.
Measure the actual 32-channel tanh gain at onset-weighted 200 ms buckets, after
excluding empty prefixes. Compare a shorter mask on the same checkpoint. This
does not measure ranking effects or replace a retrained G16 control.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_train as exp  # noqa: E402

ROOT = exp.data.RUN_DIR / "context"


def decomposition(means, mass, square, change):
    """Orthogonal sum of a global constant vector, chart residuals and temporal residuals."""
    n = mass.sum()
    g = np.average(means, weights=mass, axis=0)
    global_ss = n * (g @ g)
    between = np.sum(mass[:, None]*(means-g)**2)
    within = square - global_ss - between
    return dict(onsets=int(n), charts=len(mass), rms_gain=float(np.sqrt(square/(n*len(g)))),
                constant_share=float(global_ss/square), chart_share=float(between/square),
                time_share=float(within/square), rms_after_centering=float(np.sqrt((between+within)/(n*len(g)))),
                rms_mask_change=float(np.sqrt(change/(n*len(g)))),
                mask_change_to_centered_rms=float(np.sqrt(change/(between+within))))


def moments(x, w):
    """Store weighted sums for a global centered RMS, across all charts and times."""
    x = x.double()
    w = w.double()[..., None]
    return torch.cat([w.sum().view(1), (w*x.square()).sum().view(1), (w*x).sum((0, 1))])


def relative_spread(parts):
    sums = torch.stack(parts).sum(0)
    mass, energy = sums[:2]
    centered = (energy - sums[2:].square().sum()/mass).clamp_min(0.)
    return float((centered / energy).sqrt())


def capture(model, dummy, raw, lengths, weights, stages):
    """Hook the full-horizon pass only. Join each layer's consecutive query chunks."""
    reader = model.history
    bank, left, right = [], [], []
    modules = (reader.keys, *reader.layers)
    handles = [module.register_forward_hook(lambda _, _args, output, buf=buf: buf.append(output))
               for module, buf in zip(modules, (bank, left, right), strict=True)]
    try:
        c = reader(dummy, raw, lengths)
    finally:
        for handle in handles:
            handle.remove()
    projected = model.gain(c)
    full = torch.tanh(projected)
    # One bank vector per complete 4 s window. Query features use onset weights
    # and exclude the first 7 s. Ignore empty windows created by batch padding.
    if bank:
        ends = 100 * (torch.arange(bank[0].size(1)) + 4)
        complete = ends[None, :] <= lengths[:, None]
        stages["bank"].append(moments(bank[0], complete))
        for label, x in (("block1", torch.cat(left, dim=1)), ("block2", torch.cat(right, dim=1)),
                         ("before_tanh", projected), ("gain", full)):
            stages[label].append(moments(x[:, 35:], weights[:, 35:]))
    return full.double()


@torch.inference_mode()
def run(cache, ids, models):
    stats = {(seed, start): [] for seed in models for start in (7, 60)}
    stages = {seed: {k: [] for k in ("bank", "block1", "block2", "before_tanh", "gain")}
              for seed in models}
    for step, group in enumerate(exp.train.groups(ids, cache.frames, 240000)):
        _, raw, p, lengths = cache.batch(group)
        weights = p.unflatten(1, (-1, 10)).sum(2).double()
        torch.testing.assert_close(raw[:, ::3].sum((1, 2)), p.sum(1), atol=0, rtol=0)
        dummy = raw.new_zeros(1).expand(len(group), p.size(1), 96)
        for seed, model in models.items():
            reader = model.history
            assert reader.fixed_query and reader.horizon == 60
            full = capture(model, dummy, raw, lengths, weights, stages[seed])
            try:
                reader.horizon = 16
                short = torch.tanh(model.gain(reader(dummy, raw, lengths))).double()
            finally:
                reader.horizon = 60
            # Every complete history window is common to the masks up to t=16 s.
            torch.testing.assert_close(full[:, :81], short[:, :81], atol=1e-5, rtol=1e-5)
            for start in (7, 60):
                w = weights[:, 5*start:]
                v = full[:, 5*start:]
                mass = w.sum(1)
                keep = mass > 0
                means = (w[..., None] * v).sum(1)[keep] / mass[keep, None]
                square = (w * v.square().sum(2)).sum().item()
                change = (w * (v-short[:, 5*start:]).square().sum(2)).sum().item()
                stats[seed, start].append((means.numpy(), mass[keep].numpy(), square, change))
        if step % 40 == 0:
            print("Batches checked", step+1, flush=True)
    output = {}
    for (seed, start), rows in stats.items():
        means, mass, squares, changes = zip(*rows)
        output.setdefault(seed, {})[start] = decomposition(np.concatenate(means), np.concatenate(mass),
                                                          sum(squares), sum(changes))
    spreads = {seed: {k: relative_spread(v) for k, v in parts.items()} for seed, parts in stages.items()}
    return output, spreads


def main():
    meta = json.loads((ROOT / "summary.json").read_text())
    features = ROOT.parent / "val_features.csv"
    cache = exp.data.ChartCache(exp.data.CACHE_DIR)
    if (meta["split"] != "val" or exp.train.digest(features) != meta["common"]["val_features_sha256"]
            or exp.train.digest(exp.data.CACHE_DIR/"index.json") != meta["common"]["cache_sha256"]
            or exp.train.digest(exp.ROOT/"dcr/cnn_context.py") != meta["common"]["context_code_sha256"]):
        raise ValueError("Wrong P4 validation cache, model code, or chart IDs")
    ids = pd.read_csv(features).beatmap_id.tolist()
    models, hashes = {}, {}
    for seed in meta["seeds"]:
        folder = ROOT / str(seed) / "G"
        row = json.loads((folder/"result.json").read_text())
        path = folder / "final.pt"
        hashes[seed] = exp.train.digest(path)
        if (hashes[seed] != row["checkpoint_sha256"] or row["arm"] != "G" or row["seed"] != seed
                or row["val_scores_sha256"] != meta["runs"][str(seed)]["scores"]["G"]):
            raise ValueError(f"Unexpected G checkpoint for seed {seed}")
        model = exp.Branch("G")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        models[seed] = model.eval()
    results, spreads = run(cache, ids, models)
    exp.train.dump(ROOT / "gain.json", dict(split="val", precision="fp32", checkpoint_sha256=hashes,
                   by_seed_and_start_seconds=results, stage_centered_to_total_rms=spreads,
                   weighting="bank: complete 4 s windows; query: onsets at bucket starts >= cutoff"))
    print(json.dumps(results, indent=2))
    print(spreads)


if __name__ == "__main__":
    main()
