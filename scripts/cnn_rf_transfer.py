"""Replay the locked S checkpoint on the destination GPU before inserting a hybrid block."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_train as rf  # noqa: E402

_prepare = rf.prepare
_initialize = rf.initialize
_probe = rf.probe


def prepare(seed, device):
    """Use the archived OD scaler only after verifying every float32 input bit."""
    ctx = _prepare(seed, device)
    source = json.loads((rf.OUTPUT / str(seed) / "S/warm/result.json").read_text())["scaler"]
    current = ctx[-1]["scaler"]
    if {k: v for k, v in current.items() if k not in ("mean", "std")} != {
            k: v for k, v in source.items() if k not in ("mean", "std")}:
        raise ValueError("Changed OD cohort")
    for key in ("mean", "std"):
        if abs(source[key]-current[key]) > np.spacing(source[key]):
            raise ValueError("Unexpected OD statistics")
    table = pd.read_csv(rf.old.OD_TABLE, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    z = ((table.od - source["mean"]) / source["std"]).astype(np.float32)
    actual = pd.Series(ctx[0].od).loc[z.index].to_numpy(np.float32)
    if len(actual) != len(ctx[0].od) or not np.array_equal(actual.view(np.uint32), z.to_numpy().view(np.uint32)):
        raise ValueError("Different OD input values")
    ctx[-1]["scaler"] = source
    return ctx


def measured_probe(*args):
    """Digest all chart scores used for the original training probe, including their IDs."""
    predict = rf.predict
    fingerprints = []

    def capture(*values):
        scores = predict(*values)
        h = hashlib.sha256()
        for bid, score in sorted(scores.items()):
            h.update(int(bid).to_bytes(8, "little"))
            h.update(np.asarray(score, dtype="<f8").tobytes())
        fingerprints.append(h.hexdigest())
        return scores

    with patch.object(rf, "predict", capture):
        probe = _probe(*args)
    fingerprint, = fingerprints
    return probe, fingerprint


def runtime():
    return dict(name=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())


def load_reference(seed):
    folder = rf.OUTPUT / "resume_logs"
    checks = [json.loads((folder / f"preflight_{i}.json").read_text()) for i in (0, 1)]
    if any(not runtime().items() <= row.items() for row in checks):
        raise ValueError("Preflight device or runtime changed")
    refs = [row["starts"][str(seed)] for row in checks]
    if refs[0] != refs[1]:
        raise ValueError("Different warm replay across the two devices")
    return refs[0]


def initialize(ctx, arm, stage):
    model, cfg = _initialize(ctx, arm, stage)
    if stage == "warm":
        return model, cfg
    if arm not in rf.RADII:
        raise ValueError("Transfer only applies to hybrid arms")
    ref = load_reference(cfg["seed"])
    if (ref["checkpoint"] != cfg["warm_sha256"] or ref["source"]["loss"] != cfg["warm_loss"]
            or ref["attention"] != cfg["attn_init_sha256"]):
        raise ValueError("Preflight checkpoint or initialization changed")
    # The original trainer compares the inserted model to this same-device S replay.
    cfg["transfer"] = dict(ref, runtime=runtime(), adapter_sha256=rf.train.digest(__file__))
    cfg["warm_loss"] = ref["local"]["loss"]
    return model, cfg


def checked_probe(model, cache, plan, device, step, views):
    if views // 50000 != 2:
        return _probe(model, cache, plan, device, step, views)
    seed, = [s for s in range(3) if rf.data.SCHEDULES[s][0] == (step, views)]
    ref = load_reference(seed)
    value, digest = measured_probe(model, cache, plan, device, step, views)
    if value != ref["local"] or digest != ref["score_sha256"]:
        raise ValueError("Inserting attention changed one or more warm probe predictions")
    print("Verified all initial probe scores", value["charts"], digest, flush=True)
    return dict(value, score_sha256=digest)


if __name__ == "__main__":
    action = sys.argv.pop(1)
    if action == "train":
        execute = rf.main
    elif action == "diagnostics":
        from scripts import cnn_rf_diagnostics
        execute = cnn_rf_diagnostics.main
    else:
        raise ValueError(action)
    with (patch.object(rf, "prepare", prepare), patch.object(rf, "initialize", initialize),
          patch.object(rf, "probe", checked_probe)):
        execute()
