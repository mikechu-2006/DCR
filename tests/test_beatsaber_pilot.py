"""Integration checks for the Beat Saber direction pilot, no account data."""

from types import SimpleNamespace
import json

import numpy as np
import torch

from scripts.beatsaber_pilot import Charts, pair_loss, train
from scripts.beatsaber_prepare import fingerprint, duplicates


def test_copy_and_mirror_screen():
    chart = np.array([[i / 5, i % 4, i % 3, i % 2, i % 9] for i in range(100)])
    mirror = chart.copy()
    mirror[:, 0] += 30
    mirror[:, 1] = 3 - chart[:, 1]
    mirror[:, 3] = 1 - chart[:, 3]
    mirror[:, 4] = np.array([0, 1, 3, 2, 5, 4, 7, 6, 8])[chart[:, 4].astype(int)]
    altered = chart.copy()
    altered[15, 1] = 0
    ids = ["a", "b", "c"]
    rows = duplicates(
        ids, [fingerprint(m) for m in (chart, mirror, altered)], dict(zip(ids, ids))
    )
    assert len(rows) == 3
    assert ("a", "b", 1.0) in rows
    assert 0.8 < min(r[2] for r in rows) < 1.0


def test_pilot_handoff_and_sign(tmp_path):
    # Input 0 wins the comparison, so descent should decrease d0 relative to d1.
    scores = torch.zeros(2, 2, requires_grad=True)
    loss = pair_loss(scores, [0], [1], torch.ones(1), torch.zeros(()))
    loss.backward()
    assert scores.grad[0, 0] > 0 > scores.grad[1, 0]
    data = tmp_path / "worker"
    data.mkdir()
    np.savez(
        data / "charts.npz",
        frame=[6, 0, 6, 20, 13, 14],
        channel=[2, 1, 3, 2, 3, 2],
        value=np.ones(6, np.float32),
        frame_ptr=[0, 1, 3, 4, 6],
        events=[3, 0, 3, 10, 6, 6],
        events_ptr=[0, 1, 3, 4, 6],
        length=[10, 16, 22, 18],
    )
    np.savez(
        data / "draws.npz",
        i=[0, 1, 1, 0, 0, 1],
        j=[1, 0, 0, 1, 1, 0],
        y=np.array([1, 0, 0, 1, 1, 0], np.float32),
        seed=0,
        n_train=2,
    )
    cache = Charts(data / "charts.npz", torch.device("cpu"))
    x, mass, lengths = cache.batch(np.array([3, 0]))
    assert x[0, 3, 13] == x[1, 2, 6] == 1 and x.sum() == 3
    assert mass[0, 6] == 2 and mass[1, 3] == 1 and mass.sum() == 3
    assert lengths.tolist() == [18, 10]
    marker = tmp_path / "yield"
    args = SimpleNamespace(
        device="cpu",
        data=data,
        batch=2,
        frames=22,
        lr=0.0005,
        out=tmp_path,
        yield_file=marker,
    )
    marker.touch()
    train(args)
    with np.load(tmp_path / "val_2.npz") as z:
        assert not z["u"].any()
    marker.unlink()
    train(args)
    stages = [
        json.loads(line)
        for line in (tmp_path / "stages.jsonl").read_text().splitlines()
    ]
    assert [s["start"] for s in stages] == [0, 2]
    with np.load(tmp_path / "val_6.npz") as z:
        assert len(z["d"]) == 2 and np.isfinite(z["d"]).all()
        assert z["u"].any()


def test_family_sensitivity_against_direct_pairs():
    from scripts.beatsaber_sensitivity import resample

    group = np.repeat(np.arange(3), 2)
    val = SimpleNamespace(
        families=group,
        offsets=np.array([0, 6]),
        index=np.arange(6),
        acc=np.arange(6)[::-1],
    )
    pred = np.array([1, 0, 3, 2, 5, 4])
    result = resample(val, dict(H60=np.arange(6), other=pred), repeats=250, seed=5)
    samples = np.random.default_rng(5).multinomial(3, [1 / 3] * 3, size=250)
    rows = []
    for count in samples:
        weight = diff = 0
        for i in range(6):
            for j in range(i + 1, 6):
                w = count[group[i]] * (1 if group[i] == group[j] else count[group[j]])
                weight += w
                diff += w * (pred[i] > pred[j])
        rows.append(100 * diff / weight)
    out = result["H60_minus_reference_pp"]["other"]
    np.testing.assert_allclose(out["range95"], np.quantile(rows, [0.025, 0.975]))
    np.testing.assert_allclose(out["point"], 20)
