"""Exercise the actual seed 0 pair and the paired frozen rasters without updates."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_njs192_train import (
    MANIFEST,
    BeatSaberNJS192,
    PhaseCharts,
    digest,
    verify,
    read_plan,
    pair_loss,
)
from dcr.beatsaber_njs import BeatSaberNJS
from dcr.beatsaber_phase import phase_ms


def check(data, all_charts=False):
    if digest(data / "manifest.json") != MANIFEST:
        raise ValueError("Mismatched 900k inputs")
    meta = verify(data)
    i, j, y = read_plan(data, meta, 0)
    n = meta["n_train"]
    assert n == 2470 and meta["n_val"] == 582 and len(y) == 900000
    charts = PhaseCharts(data, torch.device("cpu"), n)
    assert len(charts.length) == n + 582
    original = charts.length.copy()
    for chart in range(n) if all_charts else np.arange(0, n, 137):
        size, loc, val, ev = charts.cached(int(chart), 0)
        assert size == original[chart]
        for (ptr, coords, weight), idx, v in zip(charts.sparse, (loc, ev), (val, None)):
            section = slice(*ptr[chart : chart + 2])
            np.testing.assert_array_equal(idx, coords[section].numpy())
            if v is not None:
                np.testing.assert_array_equal(v, weight[section].numpy())
    print("zero-phase parity OK", charts.cached.cache_info(), flush=True)
    torch.manual_seed(0)
    base = BeatSaberNJS()
    torch.manual_seed(0)
    model = BeatSaberNJS192()
    old = base.state_dict()
    assert sum(t.numel() for t in model.parameters()) == 922947
    assert all(
        torch.equal(value, old[k])
        for k, value in model.state_dict().items()
        if not k.startswith("conv")
    )
    assert (
        not model.conv1.weight[:, 128].count_nonzero() and model.njs_slope.item() == 0.0
    )
    k = int(
        np.argmin(
            np.maximum(original[i], original[j])
            + 1e6 * (charts.z[i].numpy() == charts.z[j].numpy())
        )
    )
    ids = np.array([i[k], j[k]])
    score = charts.train_predict(model, ids, True, 128000, 0, 0)
    loss = pair_loss(score, [0], [1], torch.tensor([float(y[k])]), torch.zeros(()))
    loss.backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters()
    )
    assert model.njs_slope.grad.abs() > 0 and model.conv1.weight.grad[:, 128].norm() > 0
    with torch.no_grad():
        torch.testing.assert_close(
            charts.train_predict(model, ids, True, 128000, 0, 0), score, rtol=0, atol=0
        )
        v = np.array([n + int(np.argmin(charts.length[n:]))])
        pred = charts.predict(model.eval(), v, False, 128000)
        assert pred.isfinite().all() and not pred[:, 1].any()
    np.testing.assert_array_equal(original, charts.length)
    assert charts.active is None
    print(
        "paired trunk, NJS gradients, deterministic phase, unshifted validation forward OK",
        float(loss.detach()),
        [phase_ms(0, 0, int(c)) for c in ids],
        torch.__version__,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("worker"))
    p.add_argument("--all-charts", action="store_true")
    check(**vars(p.parse_args()))
