"""Check the formal worker on synthetic charts. No leaderboard or GPU required."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts.beatsaber_njs_train import digest, main as wide_main, milestones
from scripts.beatsaber_njs64_train import main as narrow_main


def test_schedule():
    points = milestones(300000)
    assert points == [2000, 10000, 30000, 60000, 100000, 150000, 200000, 250000, 300000]
    assert all(n % 16 == 0 for n in points)


@pytest.mark.parametrize("main", [wide_main, narrow_main], ids=["96", "64"])
def test_train_and_resume(tmp_path, main):
    data = tmp_path / "data"
    data.mkdir()
    np.savez(
        data / "charts.npz",
        length=[14, 18, 22, 26, 28],
        frame=[0, 0, 5, 6, 3],
        frame_ptr=np.arange(6),
        channel=[5, 4, 3, 2, 1],
        value=np.ones(5, dtype="f4"),
        events=[0, 0, 2, 3, 1],
        events_ptr=np.arange(6),
    )
    np.save(data / "njs.npy", np.array([-1.0, 1.0, -0.5, 0.2, 0.8], dtype="f4"))
    for seed in range(3):
        np.savez(
            data / f"draws_{seed}.npz",
            i=[0, 1] * 6,
            j=[1, 0] * 6,
            y=np.array([1, 0] * 6, dtype="f4"),
            seed=seed,
            n_train=2,
        )
    meta = dict(
        pairs=12,
        seeds=[0, 1, 2],
        n_train=2,
        n_val=3,
        njs_mean=16.0,
        njs_std=2.0,
        files={p.name: digest(p) for p in data.iterdir()},
    )
    (data / "manifest.json").write_text(json.dumps(meta))
    args = SimpleNamespace(
        data=data,
        out=tmp_path / "resumed",
        frames=128,
        batch=2,
        lr=0.0005,
        seeds=None,
        pause_file=tmp_path / "pause",
        device="cpu",
    )
    args.pause_file.touch()
    main(args)

    def read(folder, step="latest"):
        return torch.load(folder / f"{step}.pt", weights_only=True, map_location="cpu")

    assert read(args.out / "seed0")["seen"] == 2
    args.pause_file.unlink()
    main(args)
    for seed in range(3):
        folder = args.out / f"seed{seed}"
        assert read(folder, "state_4")["seen"] == 4
        assert read(folder, "state_12")["seen"] == 12
        assert (
            digest(folder / "latest.pt")
            == json.loads((folder / "done.json").read_text())["sha256"]
        )
        assert not np.load(folder / "val_4.npz")["u"].any()
        assert np.load(folder / "val_12.npz")["u"].any()
        assert read(folder)["model"]["njs_slope"].item() != 0.0
        assert read(folder)["model"]["conv1.weight"][:, 128].abs().sum() > 0.0
    model = read(args.out / "seed0")["model"]
    args.seeds = [0]
    args.out = tmp_path / "fresh"
    main(args)
    for k, t in read(args.out / "seed0")["model"].items():
        torch.testing.assert_close(model[k], t, rtol=0, atol=0)
    args.lr = 0.001
    with pytest.raises(ValueError, match="Different run"):
        main(args)
    (data / "njs.npy").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Worker files"):
        main(args)
