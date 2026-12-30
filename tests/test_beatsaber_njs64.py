"""Regression controls on the single architectural change to the NJS worker."""

import inspect
import torch

from dcr.beatsaber_njs import BeatSaberNJS
from dcr.beatsaber_njs64 import BeatSaberNJS64
from scripts import beatsaber_njs_train as wide, beatsaber_njs64_train as narrow


def test_identical_protocol():
    expected = (
        inspect.getsource(wide.train_seed)
        .replace("BeatSaberNJS()", "BeatSaberNJS64()")
        .replace("stem=[96] * 3", "stem=[64, 64, 96]")
    )
    assert expected == inspect.getsource(narrow.train_seed)
    assert inspect.getsource(wide.main) == inspect.getsource(narrow.main)
    assert narrow.SOURCES[: len(wide.SOURCES)] == wide.SOURCES
    assert BeatSaberNJS64.forward is BeatSaberNJS.forward


def test_width_and_initialization():
    for seed in range(3):
        torch.manual_seed(seed)
        baseline = BeatSaberNJS()
        end = torch.get_rng_state()
        torch.manual_seed(seed)
        model = BeatSaberNJS64()
        assert torch.equal(torch.get_rng_state(), end)
        assert sum(t.numel() for t in model.parameters()) == 614851
        assert [
            tuple(conv.weight.shape) for conv in (model.conv1, model.conv2, model.conv3)
        ] == [(64, 129, 5), (64, 64, 5), (96, 64, 5)]
        assert model.conv3.stride == (2,)
        assert not model.conv1.weight[:, 128].count_nonzero()
        base = baseline.state_dict()
        for key, t in model.state_dict().items():
            if not key.startswith(("conv1.", "conv2.", "conv3.")):
                assert torch.equal(t, base[key]), key


def test_completed_run_requires_matching_architecture(tmp_path, monkeypatch):
    import json
    import pytest
    from scripts import beatsaber_njs_queue as queue

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "run/seed0"
    folder.mkdir(parents=True)
    state = folder / "state_300000.pt"
    state.write_bytes(b"snapshot")
    (folder / "done.json").write_text(
        json.dumps(dict(seed=0, seen=300000, sha256=wide.digest(state)))
    )
    (folder / "config.json").write_text(
        json.dumps(dict(model=narrow.MODEL, stem=[64, 64, 96]))
    )
    (folder / "val_300000.npz").touch()
    assert queue.complete(0, 300000, stem64=True)
    with pytest.raises(RuntimeError, match="Unexpected architecture"):
        queue.complete(0, 300000)


def test_checkpoint_replay(tmp_path, monkeypatch):
    import json
    import numpy as np
    from scripts import beatsaber_njs64_replay as replay

    monkeypatch.chdir(tmp_path)
    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "manifest.json").write_text("{}")
    monkeypatch.setattr(
        replay,
        "verify",
        lambda folder: dict(n_train=2470, seeds=[0, 1, 2], pairs=300000),
    )

    class TinyCharts:
        def __init__(self, *args):
            pass

        def predict(self, model, ids, use_u, max_frames):
            assert not model.training and use_u and not torch.is_grad_enabled()
            return torch.tensor(np.stack((ids, -ids), axis=1), dtype=torch.float32)

    monkeypatch.setattr(replay, "NJSCharts", TinyCharts)
    cfg = dict(
        model=narrow.MODEL,
        manifest_sha256=wide.digest(worker / "manifest.json"),
        sources={name: wide.digest(wide.ROOT / name) for name in narrow.SOURCES},
    )
    model = BeatSaberNJS64()
    for seed in [0, 1, 2]:
        folder = tmp_path / "run" / f"seed{seed}"
        folder.mkdir(parents=True)
        rows = []
        for step in (200000, 300000):
            path = folder / f"state_{step}.pt"
            torch.save(
                dict(
                    seen=step,
                    config=dict(cfg, seed=seed),
                    log_beta=torch.tensor(0.0),
                    model=model.state_dict(),
                ),
                path,
            )
            rows.append(
                json.dumps(dict(event="saved", seen=step, sha256=wide.digest(path)))
            )
        (folder / "metrics.jsonl").write_text("\n".join(rows) + "\n")
    replay.replay()
    replay.replay()
    artifacts = list((tmp_path / "run/replay").glob("*.npz"))
    assert len(artifacts) == 6
    for path in artifacts:
        with np.load(path) as data:
            assert len(data["d"]) == 512
            np.testing.assert_array_equal(data["d"], data["ids"])
            np.testing.assert_array_equal(data["u"], -data["ids"])
