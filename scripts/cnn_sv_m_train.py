"""Paired P4 M experiment with both SV channels disabled from initialization."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_rf_train as rf  # noqa: E402

OUTPUT = rf.data.RUN_DIR / "sv_extreme" / "M_no_sv"


class NoSVM(rf.ReceptiveCNN):
    """Same M weights and tensor geometry. No speed values or event markers."""

    def __init__(self, arm, seed, stats=None):
        if arm != "M":
            raise ValueError("Expected M")
        super().__init__(arm, seed, stats)

    def forward(self, x, od, p, lengths, **kwargs):
        masked = x.clone()
        masked[:, 17:19].zero_()
        return super().forward(masked, od, p, lengths, **kwargs)


def prepare(seed, device):
    *data, cfg = rf.prepare(seed, device)
    cfg = dict(
        cfg,
        ablation="M_no_sv",
        disabled_channels=["sv", "sv_change"],
        ablation_sha256=rf.train.digest(__file__),
    )
    return (*data, cfg)


@contextmanager
def experiment():
    """Scope the original trainer's model factory and warm checkpoint lookup."""
    original = rf.OUTPUT, rf.ReceptiveCNN
    try:
        rf.OUTPUT, rf.ReceptiveCNN = OUTPUT, NoSVM
        yield
    finally:
        rf.OUTPUT, rf.ReceptiveCNN = original


def load_final(seed, device):
    ctx = prepare(seed, torch.device("cuda"))
    with experiment():
        model, cfg = rf.initialize(ctx, "M", "joint")
        state, _ = rf.load_checkpoint(OUTPUT / str(seed) / "M", cfg)
        model.load_state_dict(state)
    return model.to(device).eval(), *ctx[:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3), required=True)
    parser.add_argument("--stage", choices=("warm", "joint", "both"), default="both")
    args = parser.parse_args()
    device = torch.device("cuda")
    ctx = prepare(args.seed, device)
    stages = ("warm", "joint") if args.stage == "both" else (args.stage,)
    path = OUTPUT / str(args.seed) / "M"
    with experiment():
        for stage in stages:
            folder = path / "warm" if stage == "warm" else path
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "train.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                rf.fit(folder, ctx, "M", stage, device)


if __name__ == "__main__":
    main()
