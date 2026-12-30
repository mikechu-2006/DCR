"""Training, invariance and checkpoint-resume checks with no real player data."""

import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from dcr.beatsaber_phase import phase_ms
from dcr.beatsaber_njs import BeatSaberNJS
from scripts import beatsaber_njs192_train as train


def test_trunk_and_schedule():
    assert train.POINTS[-1] == 900000 and all(k % 16 == 0 for k in train.POINTS)
    assert train.SCALE_AFTER == 100000
    assert train.learning_rate(0.0005, 900000, 900000) == pytest.approx(0.00005)
    assert train.learning_rate(0.0005, 9000, 900000) == pytest.approx(0.0005, rel=0.001)
    torch.manual_seed(0)
    wide = BeatSaberNJS().state_dict()
    torch.manual_seed(0)
    net = train.BeatSaberNJS192()
    assert sum(p.numel() for p in net.parameters()) == 922947
    assert not net.conv1.weight[:, 128].count_nonzero()
    for key, v in net.state_dict().items():
        if not key.startswith("conv"):
            torch.testing.assert_close(v, wide[key], atol=0, rtol=0)
    assert set(phase_ms(0, i, 42) for i in range(256)) == set(range(20))


def test_phase_and_exact_restart(tmp_path, monkeypatch):
    data = tmp_path / "worker"
    data.mkdir()
    np.savez(
        data / "charts.npz",
        length=[2, 2, 2],
        frame=[0, 0, 0],
        channel=[1, 2, 3],
        value=np.ones(3, dtype="f4"),
        events=[0, 0, 0],
        frame_ptr=np.arange(4),
        events_ptr=np.arange(4),
    )
    np.savez(
        data / "phase_events.npz",
        times=np.zeros(2),
        channels=np.array([1, 2], dtype="u1"),
        values=np.ones(2),
        ptr=np.arange(3),
        walls=np.zeros((0, 3)),
        wall_ptr=np.zeros(3, dtype=int),
        note_times=np.zeros(2),
        note_ptr=np.arange(3),
    )
    np.save(data / "njs.npy", np.array([-1.0, 1.0, 0.1], dtype="f4"))
    np.savez(
        data / "draws_0.npz",
        i=[0, 1] * 6,
        j=[1, 0] * 6,
        y=np.array([1, 0] * 6, dtype="f4"),
        seed=0,
        n_train=2,
    )
    meta = dict(
        pairs=12,
        seeds=[0],
        n_train=2,
        n_val=1,
        njs_mean=16.0,
        njs_std=2.0,
        files={p.name: train.digest(p) for p in data.iterdir()},
    )
    (data / "manifest.json").write_text(json.dumps(meta))
    monkeypatch.setattr(train, "MANIFEST", train.digest(data / "manifest.json"))
    monkeypatch.setattr(train, "POINTS", [4, 8, 12])
    monkeypatch.setattr(train, "SCALE_AFTER", 4)
    monkeypatch.setattr(train, "LR_WARMUP", 2)
    charts = train.PhaseCharts(data, torch.device("cpu"), 2)
    ids = np.array([0, 1])
    for ms in range(20):
        t, idx, value, events = charts.cached(1, ms)
        assert events[0] == (ms + 5) // 20
        assert idx[0] // 128 == ms // 10 and t > idx[-1] // 128
        assert value.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        charts.train_predict(None, np.array([2]), True, 128, 0, 1)

    class Check(torch.nn.Module):
        def forward(self, x, p, length, njs, use_u):
            center = (x.sum(1) * torch.arange(x.shape[2])).sum(1)
            return center, p.argmax(1).float()

    # predict groups charts by length, then restores the caller's chart order.
    for step in [0, 4, 11, 12]:
        for order in [ids, ids[::-1].copy()]:
            expected = torch.tensor([phase_ms(0, step, c) for c in order])
            pred = charts.train_predict(Check(), order, True, 256, 0, step)
            torch.testing.assert_close(pred[:, 0], expected / 10.0)
            torch.testing.assert_close(pred[:, 1], ((expected + 5) // 20).float())
    assert charts.active is None and charts.batch(np.array([2]))[0][0, 3, 0] == 1.0
    args = SimpleNamespace(
        data=data,
        out=tmp_path / "interrupted",
        frames=128,
        batch=2,
        lr=0.0005,
        seeds=[0],
        pause_file=tmp_path / "pause",
        device="cpu",
    )
    args.pause_file.touch()
    train.main(args)
    folder = args.out / "seed0"
    assert (
        torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)["seen"]
        == 2
    )
    args.pause_file.unlink()
    train.main(args)
    args.out = tmp_path / "fresh"
    train.main(args)

    def read(f):
        return torch.load(f / "state_12.pt", map_location="cpu", weights_only=True)

    a, b = read(folder), read(args.out / "seed0")
    for k, v in a["model"].items():
        torch.testing.assert_close(v, b["model"][k], rtol=0, atol=0)
    assert a["config"]["stem"] == [192, 192, 96]
    assert not np.load(folder / "val_4.npz")["u"].any()
    assert np.load(folder / "val_12.npz")["u"].any()
