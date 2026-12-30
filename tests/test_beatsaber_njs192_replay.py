"""Synthetic zero-phase replay of the wide H60 snapshots, including resume."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import beatsaber_njs192_replay as replay


def test_checkpoint_replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    worker, parent = Path("worker"), Path("run/seed0")
    worker.mkdir()
    parent.mkdir(parents=True)
    n = 2470
    count = n + 1  # One unused validation chart.
    # Every synthetic chart has a single event at frame 2 and pooling token 1.
    np.savez(
        worker / "charts.npz",
        frame=np.full(count, 2),
        frame_ptr=np.arange(count + 1),
        events=np.ones(count, dtype=int),
        events_ptr=np.arange(count + 1),
        length=np.full(count, 8),
        channel=np.zeros(count, dtype=int),
        value=np.arange(count, dtype=np.float32),
    )
    np.save(worker / "njs.npy", np.resize([-1, 1], count).astype(np.float32))
    np.savez(worker / "draws_0.npz", seed=0)
    files = {p.name: replay.digest(p) for p in worker.iterdir()}
    manifest = worker / "manifest.json"
    manifest.write_text(
        json.dumps(dict(n_train=n, n_val=1, pairs=900000, seeds=[0], files=files))
    )
    cfg = dict(
        model=replay.MODEL,
        seed=0,
        manifest_sha256=replay.digest(manifest),
        sources={name: replay.digest(replay.ROOT / name) for name in replay.SOURCES},
    )
    model = replay.BeatSaberNJS192()
    rows = []
    for step in (200000, 300000, 600000, 900000):
        file = parent / f"state_{step}.pt"
        torch.save(
            dict(
                seen=step,
                config=cfg,
                log_beta=torch.tensor(0.0),
                model=model.state_dict(),
            ),
            file,
        )
        rows.append(
            json.dumps(dict(event="saved", seen=step, sha256=replay.digest(file)))
        )
    (parent / "metrics.jsonl").write_text("\n".join(rows) + "\n")

    calls = []

    def forward(self, x, mass, lengths, njs, use_u):
        assert not self.training and use_u and not torch.is_grad_enabled()
        assert x.device.type == "cpu" and x.dtype == torch.float32
        assert torch.all(lengths == 8) and torch.all(mass[:, 1] == 1)
        calls.append(len(x))
        return x[:, 0, 2], njs * 0.1

    monkeypatch.setattr(replay.BeatSaberNJS192, "forward", forward)
    pause = Path("pause")
    pause.touch()
    replay.replay()
    assert not calls
    pause.unlink()
    replay.replay()
    replay.replay()
    assert sum(calls) == 4 * 512
    ids = np.random.default_rng(20261228).choice(n, 512, replace=False)
    for step in (200000, 300000, 600000, 900000):
        with np.load(f"run/replay/seed0_{step}.npz") as z:
            assert set(z.files) == {"ids", "d", "u", "beta", "sha"}
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["d"], ids)
            np.testing.assert_allclose(z["u"], (2 * (ids % 2) - 1) * 0.1)
            assert float(z["beta"]) == 1.0
            assert str(z["sha"]) == replay.digest(parent / f"state_{step}.pt")
    (parent / "state_300000.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unverified checkpoint"):
        replay.replay()
