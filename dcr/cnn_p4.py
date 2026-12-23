"""Current DCR CNN cohort. The original cnn_history_* entry points are frozen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dcr import cnn_history_data as history

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "cnn_p4_fixed180_a995_s1_sv35"
SPLIT = ROOT / "data/processed" / f"{PROTOCOL}.parquet"
SPLIT_INFO = ROOT / "manifests" / f"{PROTOCOL}.json"
CHARTS = SPLIT_INFO.with_suffix(".csv.gz")
RUN_DIR = ROOT / "runs/cnn_p4_sv35"
PARTS = ("train", "val", "test")
FILES = {s: SPLIT.with_suffix("") / f"{s}.parquet" for s in PARTS}


def rows_hash(rows):
    values = pd.util.hash_pandas_object(rows, index=False).to_numpy("<u8")
    return hashlib.sha256(values.tobytes()).hexdigest()


def manifest():
    info = json.loads(SPLIT_INFO.read_text())
    if info["protocol"] != PROTOCOL:
        raise ValueError("Expected the SV35 protocol")
    return info


def load_records(part=None):
    """Return a checked single split or the complete original-schema table."""
    if part is not None and part not in PARTS:
        raise ValueError(f"Unknown P4 partition: {part!r}")
    info = manifest()
    expected = info if part is None else info["coverage"][part]
    rows = pd.read_parquet(SPLIT if part is None else FILES[part])
    if rows_hash(rows) != expected["rows_sha256"] or (
        part is not None and not rows.split.eq(part).all()
    ):
        raise ValueError("P4/SV35 rows differ from the locked manifest")
    return rows


def chart_table():
    """Retained charts with checksums, split, integer coverage counts and OD."""
    if history._sha256(CHARTS) != manifest()["chart_table_sha256"]:
        raise ValueError("Unexpected SV35 chart table")
    table = pd.read_csv(CHARTS).set_index("beatmap_id", verify_integrity=True)
    return table.loc[~table.excluded].copy()


class ChartCache:
    """Read the existing, label-free 100 Hz shards through the SV35 allowlist."""

    def __init__(self, directory=history.CACHE_DIR):
        self._source = history.ChartCache(directory)
        index = self._source.index
        if index["manifest_sha256"] != history._sha256(history.MANIFEST) or index[
            "split_sha256"
        ] != history._sha256(history.SPLIT):
            raise ValueError("Expected the pinned parent P4 input cache")
        charts = chart_table()
        checks = pd.read_csv(history.MANIFEST).set_index("beatmap_id").checksum
        if not charts.checksum.equals(checks.loc[charts.index]):
            raise ValueError("SV35 chart revisions differ from the input cache")
        self.ids = charts.index.tolist()
        self.notes = {i: self._source.notes[i] for i in self.ids}
        self.frames = {i: self._source.frames[i] for i in self.ids}
        if not np.array_equal(list(self.notes.values()), charts.notes):
            raise ValueError("Wrong onset counts in the P4 cache")

    def batch(self, ids):
        if any(i not in self.frames for i in ids):
            raise KeyError("Requested a chart outside P4/SV35")
        return self._source.batch(ids)


def training_plan(seed, budget=300000):
    """Only read training outcomes. Verify each published paired schedule."""
    from dcr.cnn_history_train import plan_digest

    plan = history.sample_plan(load_records("train"), seed, budget)
    if budget == 300000 and seed in (0, 1, 2):
        if plan_digest(plan) != manifest()["plans"][str(seed)]["sha256"]:
            raise ValueError("Training draws differ from the SV35 protocol")
    return plan


def evaluation(part, *, dan=False):
    """Full or 96.5% pairs. Test scales must always come from validation."""
    from dcr.cnn_history_eval import EvalSet
    from scripts.master_table_fixed180 import pairs

    if part not in ("val", "test"):
        raise ValueError("Expected val or test")
    rows = load_records(part)
    ds = EvalSet(rows, part)
    expected = manifest()["coverage"][part]
    if len(ds.y) != expected["pairs"]:
        raise ValueError("Unexpected SV35 pair count")
    if dan:
        # Binary ties select exactly the discarded pairs. Preserve the weights
        # computed from the full, already SV-filtered player periods.
        failed = rows.loss.to_numpy(dtype=np.float64) > np.log1p(-0.965)
        binary = pairs(rows.assign(loss=failed.astype(np.int8)), ds.pos)
        keep = binary["y"] != 0.5
        if (
            keep.sum() != expected["dan_pairs"]
            or not np.array_equal(ds.ia, binary["ia"])
            or not np.array_equal(ds.ib, binary["ib"])
            or not np.array_equal(ds.y[keep], binary["y"][keep])
        ):
            raise ValueError("Unexpected 96.5% pair selection")
        ds.ia, ds.ib, ds.y, ds.weight = (
            x[keep] for x in (ds.ia, ds.ib, ds.y, ds.weight)
        )
        accounts, ds.account = np.unique(ds.account[keep], return_inverse=True)
        ds.coverage.update(
            pairs=len(ds.y),
            comparable_accounts=len(accounts),
            comparable_segments=len(np.unique(binary["player"][keep])),
        )
    return ds
