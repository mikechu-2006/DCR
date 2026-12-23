"""Replicate the original 300k H60 protocol for two additional independent seeds."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_train as base  # noqa: E402

ROOT = base.p4.RUN_DIR / "seedmerge"
EXTRA = {
    3: (
        (1776, 100014),
        (5326, 300049),
        "0317accf6a62b647fdba7f3d6a27ed02ae3b97a4b7147acfed484f254595e454",
    ),
    4: (
        (1782, 100031),
        (5349, 300007),
        "8b3ff67fba9df9cf7476ae30696d0ca634902b2dfeb7ced3a2a9233baefeb173",
    ),
}


@contextmanager
def original_recipe(seed):
    if seed not in EXTRA:
        raise ValueError(seed)
    previous = base.schedules()
    schedules = previous + tuple(EXTRA[s][:2] for s in EXTRA)
    original_prepare = base.prepare
    ref = json.loads((base.OUTPUT / "0/H60/result.json").read_text())

    def prepare(s):
        ctx = original_prepare(s)
        cfg = ctx[-1]
        if s != seed or cfg["schedule_sha256"] != EXTRA[s][2]:
            raise ValueError("Unexpected training draws")
        if any(
            cfg[k] != ref[k]
            for k in cfg
            if k not in {"seed", "schedule_sha256", "init_sha256"}
        ):
            raise ValueError("Original trainer or SV35 data changed")
        return ctx

    with (
        patch.object(base, "schedules", return_value=schedules),
        patch.object(base, "OUTPUT", ROOT),
        patch.object(base, "prepare", prepare),
    ):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=tuple(EXTRA))
    s = parser.parse_args().seed
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with original_recipe(s):
        print("Original H60", s, EXTRA[s], torch.cuda.get_device_name(), flush=True)
        base.run(s, "S")
        base.run(s, "H60")


if __name__ == "__main__":
    main()
