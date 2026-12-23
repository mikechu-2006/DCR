"""Export the fixed gentle gap schedule locally, or train/export from the anonymous schedule."""

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_combo92_train as run  # noqa: E402

PLAN = run.ROOT / "gentle_plan"
ARM = "Gentle"


def make():
    from scripts import cnn_sv35_combo92_gap as gap

    data = gap.data
    meta = run.job.read(run.PLAN / "plans.json")
    ref = meta["plans"]["1"]
    records, _ = data.load("train")
    draws, stats = gap.sample(records, gap.train_scores(), "gentle", ref)
    expected = run.job.read(gap.OUT)["preview"]["gentle"]
    assert stats == expected
    ids, a, b, y, w = zip(*draws, strict=True)
    ci, pi = [np.r_[0, np.cumsum(list(map(len, x)))] for x in (ids, y)]
    PLAN.mkdir(parents=True, exist_ok=True)
    path = PLAN / "1.npz"
    np.savez_compressed(
        path,
        ci=ci,
        pi=pi,
        ids=np.concatenate(ids).astype(np.int64),
        a=np.concatenate(a).astype(np.uint8),
        b=np.concatenate(b).astype(np.uint8),
        y=np.concatenate(y),
        w=np.concatenate(w),
    )
    assert run.train.plan_digest(data.archive.unpack(path)) == stats["digest"]
    meta["plans"]["1"] = dict(
        steps=ref["steps"],
        views=[int(pi[k]) for k in ref["steps"]],
        digest=stats["digest"],
        sha256=run.train.digest(path),
        chart_forwards=stats["chart_forwards"],
        unique_charts=stats["charts"],
    )
    meta.update(
        sampler=run.train.digest(gap.__file__),
        policy="gentle",
        ha50=json.loads(data.MANIFEST.read_text())["coverage"]["train"]["ha50"],
    )
    run.train.dump(PLAN / "plans.json", meta)
    print(meta["plans"]["1"])


def train_model():
    original = run.context

    def context():
        ctx = original()
        meta = run.job.read(PLAN / "plans.json")
        assert meta["policy"] == "gentle"
        ctx[-1].update(
            gap_policy="gentle", sampling_source=meta["sampler"], gentle_source=run.train.digest(__file__)
        )
        return ctx

    with (
        patch.object(run, "PLAN", PLAN),
        patch.dict(run.ARMS, {ARM: 0.0}),
        patch.object(run, "context", context),
    ):
        run.run(ARM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "train", "export"])
    op = parser.parse_args().action
    os.umask(0o077)
    if op == "plan":
        make()
    else:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
        if op == "train":
            train_model()
        else:
            from scripts import cnn_sv35_combo92_export as export

            export.score([ARM])
