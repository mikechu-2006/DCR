"""SV35 with the same accounts, chart sets and windows, allowing all best ACCs above 90%."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dcr import cnn_p4 as capped

ROOT = capped.ROOT
PROTOCOL = "cnn_p4_fixed180_nocap_s1_sv35"
SPLIT = ROOT / "data/processed" / f"{PROTOCOL}.parquet"
SPLIT_INFO = ROOT / "manifests" / f"{PROTOCOL}.json"
RUN_DIR = ROOT / "runs/cnn_p4_sv35_nocap"
PARTS = capped.PARTS
FILES = {part: SPLIT.with_suffix("") / f"{part}.parquet" for part in PARTS}

# Immutable, label-free chart metadata and inputs are identical in both protocols.
CHARTS = capped.CHARTS
chart_table = capped.chart_table
ChartCache = capped.ChartCache
history = capped.history
rows_hash = capped.rows_hash


def manifest():
    info = json.loads(SPLIT_INFO.read_text())
    if info["protocol"] != PROTOCOL or info["chart_table_sha256"] != capped.manifest()["chart_table_sha256"]:
        raise ValueError("Incorrect no-ceiling SV35 manifest or chart revision")
    return info


def load_records(part=None):
    """Read a checked split without accessing any other split's scores."""
    if part is not None and part not in PARTS:
        raise ValueError(f"Unknown P4 partition: {part!r}")
    info = manifest()
    expected = info if part is None else info["coverage"][part]
    rows = pd.read_parquet(SPLIT if part is None else FILES[part])
    if (rows_hash(rows) != expected["rows_sha256"] or
            (part is not None and not rows.split.eq(part).all())):
        raise ValueError("No-ceiling SV35 records differ from the manifest")
    return rows


def training_plan(seed, budget=300000):
    """Same record-weighted sampler as the capped cohort, with its own seed digests."""
    from dcr.cnn_history_train import plan_digest

    plan = history.sample_plan(load_records("train"), seed, budget)
    if budget == 300000 and seed in (0, 1, 2) and plan_digest(plan) != manifest()["plans"][str(seed)]["sha256"]:
        raise ValueError("Unexpected no-ceiling SV35 training draws")
    return plan


def evaluation(part, *, dan=False):
    """Full comparisons, optionally restricted to 96.5% straddles with original weights."""
    from dcr.cnn_history_eval import EvalSet
    from scripts.master_table_fixed180 import pairs

    if part not in ("val", "test"):
        raise ValueError("Expected val or test")
    rows = load_records(part)
    ds = EvalSet(rows, part)
    expected = manifest()["coverage"][part]
    if len(ds.y) != expected["pairs"]:
        raise ValueError("Unexpected pair count")
    if dan:
        failed = rows.loss.to_numpy(dtype=np.float64) > np.log1p(-.965)
        binary = pairs(rows.assign(loss=failed.astype(np.int8)), ds.pos)
        keep = binary["y"] != .5
        if (keep.sum() != expected["dan_pairs"] or
                not np.array_equal(ds.ia, binary["ia"]) or
                not np.array_equal(ds.ib, binary["ib"]) or
                not np.array_equal(ds.y[keep], binary["y"][keep])):
            raise ValueError("Unexpected 96.5% pair selection")
        ds.ia, ds.ib, ds.y, ds.weight = (x[keep] for x in (ds.ia, ds.ib, ds.y, ds.weight))
        accounts, ds.account = np.unique(ds.account[keep], return_inverse=True)
        ds.coverage.update(pairs=len(ds.y), comparable_accounts=len(accounts),
                           comparable_segments=len(np.unique(binary["player"][keep])))
    return ds
