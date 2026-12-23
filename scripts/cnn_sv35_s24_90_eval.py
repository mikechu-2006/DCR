"""Original validation only. All deltas are S24 at 90 minus S24 at 50."""

import os
from pathlib import Path
import sys

import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_s24_eval as prev, cnn_sv35_s24_90_train as run


def folder(arm, seed, stage):
    assert stage == "budget" and arm in ("base", "S24")
    return (
        prev.folder("S24", seed, "extension") if arm == "base" else run.ROOT / str(seed)
    )


def audit(seed):
    parent = prev.audit("S24", seed, "extension")
    path = run.ROOT / str(seed)
    data = run.job.read(path / "result.json")
    _, net, cfg, _draws = run.build(seed)
    assert data["config"] == cfg == run.job.read(path / "config.json")
    assert run.job.check(path, cfg) and cfg["parent"] == parent["files"]["final.pt"]
    assert {"val_scores.csv", "final.pt"} <= data["files"].keys()
    ck = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
    assert ck["config"] == cfg and all(
        torch.isfinite(v).all() for v in ck["model"].values()
    )
    net.load_state_dict(ck["model"])
    assert run.job.rf.old.state_digest(net) == data["state"] != cfg["parent_state"]
    assert net.link.tolist() == data["link"] and data["link"][1] == 0
    return dict(
        parent=parent,
        files=data["files"],
        pairs=cfg["total_views"],
        seconds=data["seconds"],
        gpu=data["runtime"]["gpu"],
    )


def main():
    os.umask(0o077)
    # The local archive has the same hash as the training host's events.npz.
    if not Path("events.npz").exists():
        os.chdir(run.f.p4.RUN_DIR / "htdt/remote")
    out = dict(
        split="val",
        seeds=prev.SEEDS,
        arms={"base": "S24-50", "S24": "S24-90"},
        proof={str(i): audit(i) for i in prev.SEEDS},
        script=run.train.digest(__file__),
        metrics=run.train.digest(prev.__file__),
    )
    frames = prev.ev.p4.ChartCache().frames
    prev.ev.KINDS = ("floor",)
    for mode in ("full", "dan"):
        out[mode] = prev.evaluate(
            "budget", list(out["arms"]), mode, frames, score_folder=folder
        )
    run.train.dump(run.ROOT / "validation.json", out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
