"""CPU parity with independent masked whole-chart passes on real segment draws."""

from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_segment_train import inputs, base
from dcr.beatsaber_phase import phase_ms


def check(data):
    meta, c = inputs(data, torch.device("cpu"))
    i, j, y = base.read_plan(data, dict(meta, n_train=meta["n_segments"]), 0)
    bi, bj = c.parents[i], c.parents[j]
    assert len(y) == 900000 and int((bi == bj).sum()) == meta["same_chart"]
    short = c.length[bi] + c.length[bj]
    options = np.where((bi != bj) & (c.z[bi].numpy() != c.z[bj].numpy()), short, np.inf)
    cross = np.argmin(options)
    one = np.argmin(np.where(bi == bj, short, np.inf))
    ids = np.array([i[cross], i[one], j[cross], j[one]])
    torch.manual_seed(0)
    model = base.BeatSaberNJS192()
    assert sum(p.numel() for p in model.parameters()) == 922947
    with torch.no_grad():
        model.njs_slope.fill_(0.01)
        model.u_head.weight.normal_(std=0.01)
    lengths = c.length.copy()
    step = 13
    out = c.train_predict(model, ids, True, 128000, 0, step)
    loss = base.pair_loss(
        out, [0, 1], [2, 3], torch.tensor(y[[cross, one]]), torch.zeros(())
    )
    loss.backward()
    for p in (
        model.u_head.weight,
        model.njs_slope,
        model.conv1.weight,
        model.head.weight,
    ):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    with torch.no_grad():
        refs = []
        for s in ids:
            k = int(c.parents[s])
            row = c.cached(k, phase_ms(0, step, k))
            c.active = {k: row}
            c.length[k] = row[0]
            x, mass, length, njs = c.batch(np.array([k]))
            pos = row[3][c.groups[s]]
            mass.zero_()
            mass[0].index_add_(
                0, torch.as_tensor(pos, dtype=torch.long), torch.ones(len(pos))
            )
            refs.append(torch.cat(model(x, mass, length, njs)))
            c.active = None
            c.length[k] = lengths[k]
        torch.testing.assert_close(out, torch.stack(refs), rtol=1e-4, atol=1e-5)
        no_scale = c.train_predict(model, ids, False, 1, 0, step)
        torch.testing.assert_close(out[:, 0], no_scale[:, 0], rtol=1e-4, atol=1e-5)
        assert not no_scale[:, 1].any()
        val = meta["n_train"] + np.argmin(lengths[meta["n_train"] :])
        pred = c.predict(model, np.array([val]), True, 128000)
        assert pred.isfinite().all()
    assert c.active is None and np.array_equal(c.length, lengths)
    print(
        "OK segment parity, phase, subbatch order, gradients, validation",
        float(loss.detach()),
        flush=True,
    )


if __name__ == "__main__":
    check(Path(sys.argv[1] if len(sys.argv) > 1 else "worker"))
