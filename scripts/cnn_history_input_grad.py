"""Separate local raster sensitivity from the formal support of threshold gradients."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import _rasterize  # noqa: E402
from dcr.cnn_history_train import dump  # noqa: E402
from scripts.cnn_history_coverage import DETAILS, describe, gradient, intervals, roots  # noqa: E402

RUN = ROOT / "runs/cnn_history"
EXP = RUN / "explore"


def example(model, bid, archive):
    x, hist, mass = _rasterize(ROOT / f"data/osu_cache/{bid}.osu")
    n = x.shape[-1]
    frames = ((n + 19) // 20) * 20
    x, hist, mass = [F.pad(torch.tensor(a, dtype=torch.float32)[None], (0, size-a.shape[-1]))
                     for a, size in ((x, frames), (hist, frames), (mass, frames // 2))]
    x.requires_grad_(True)
    pred, out = model(x, hist, mass, torch.tensor([n]), return_details=True)
    np.testing.assert_allclose(pred.item(), archive.loc[bid, "original"], atol=1e-4, rtol=0)
    locations = torch.nonzero(mass[0]).flatten()
    p = mass[0, locations].numpy().astype(float)
    target = out["r"][0, locations]
    r = target.detach().numpy().astype(float)
    t = locations.numpy()
    scores = roots(r, p)
    info = {}
    for name in DETAILS:
        g = gradient(r, p, name, scores[name])
        row = describe(t, p, g, n)
        left, right = intervals(2 * t[g > 0], n)
        support = np.zeros(n, dtype=bool)
        for start, stop in zip(left, right):
            support[start:stop] = True
        deriv, = torch.autograd.grad(target, x, torch.tensor(g, dtype=x.dtype), retain_graph=True)
        q = deriv[0, :, :n].double().norm(dim=0).numpy()
        if q[~support].any() or not np.isfinite(q).all() or q.sum() == 0:
            raise AssertionError("Unexpected local gradient")
        q /= q.sum()
        # Non-overlapping seconds anchored at the start, including the final partial second.
        sec = np.add.reduceat(q, np.arange(0, n, 100))
        elapsed = np.sort(sec)[::-1].cumsum()
        row.update(intervals_s=np.stack((left/100, right/100), axis=1).tolist(),
                   peak_second=float(sec.max()), top90_one_second_bins=int(np.searchsorted(elapsed, .9)+1),
                   effective_seconds=float(1/(sec @ sec)), threshold=scores[name])
        info[name] = row
    return info


def main():
    examples = json.loads((EXP / "examples.json").read_text())
    report = {}
    for seed in range(3):
        ckpt = torch.load(RUN / str(seed) / "joint/E/final.pt", map_location="cpu", weights_only=True)
        model = CNNHistory("E", seed, 512).eval().requires_grad_(False)
        model.load_state_dict(ckpt["model"])
        archive = pd.read_csv(EXP / f"pool_cpu/{seed}/joint/E.csv", index_col=0)
        report[seed] = {bid: example(model, int(bid), archive) for bid in examples}
        print(seed, {name: [v[k] for k in ("n_active", "segments", "seconds", "notes",
                                              "peak_second", "top90_one_second_bins")]
                     for name, v in report[seed]["4962170"].items()}, flush=True)
    dump(EXP / "input_grad.json", report)


if __name__ == "__main__":
    main()
