"""Reconstruct the fixed-180, fine-tuned DCR scores with no metadata or ratings."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
COUNTS = {"val": 1450, "test": 1357}
HEADS = {
    "dcr_16": "unified/fixed180_a995_s1/d300k_lp/seed_sweep/random_s{}/d_{}_uncapped.parquet",
    "dcr_60_endpoint": "fixed180_60s/runs/head_s{}/d_{}_p2.parquet",
    "dcr_60_selected": "fixed180_60s/runs250k/head_s{}/d_{}_p2.parquet",
}


def _branches(part):
    # The report CSV has a validation prefix. Limit parsing and hashing to the
    # requested block, so validation runs never consume held-out predictions.
    with (ROOT / "report/chart_scores.csv").open("rb") as stream:
        start = 0 if part == "val" else COUNTS["val"]
        block = next(stream) + b"".join(islice(stream, start, start + COUNTS[part]))
    table = pd.read_csv(BytesIO(block), usecols=["beatmap_id", "split", *HEADS])
    if len(table) != COUNTS[part] or not table.split.eq(part).all():
        raise ValueError(f"Unexpected fixed-180 report block for {part}")
    table = table.set_index("beatmap_id", verify_integrity=True).drop(columns="split")
    audit = dict(charts=len(table), report_block_sha256=sha256(block).hexdigest(),
                 head_sha256={}, max_abs_error={})
    for name, pattern in HEADS.items():
        series = []
        for seed in range(5):
            path = pattern.format(seed, part)
            raw = (ROOT / path).read_bytes()
            audit["head_sha256"][path] = sha256(raw).hexdigest()
            head = pd.read_parquet(BytesIO(raw), columns=["beatmap_id", "d"])
            d = head.set_index("beatmap_id", verify_integrity=True).d
            if len(d) != len(table) or not np.isfinite(d.reindex(table.index)).all():
                raise ValueError(f"Unmatched scores in {path}")
            series.append(d.reindex(table.index))
        # Preserve the original float32 mean for the two 60 s exports.
        heads = pd.concat(series, axis=1)
        error = np.abs(heads.mean(axis=1).to_numpy() - table[name].to_numpy()).max()
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError(f"{part} {name}: published mean differs from five heads by {error}")
        audit["max_abs_error"][name] = float(error)
        if name != "dcr_60_selected":
            for seed, d in enumerate(series):
                table[f"{name}_s{seed}"] = d.astype(np.float64)
    return table, audit


def _pool(frame, means):
    # Match scripts/reproduce_report.py. Ensemble each branch before pooling.
    def rms(short, long):
        return np.sqrt(((frame[short] / means[short]) ** 2 + (frame[long] / means[long]) ** 2) / 2)

    out = pd.DataFrame({
        "DCR": rms("dcr_16", "dcr_60_endpoint"),
        "DCR250": rms("dcr_16", "dcr_60_selected"),
        "T16": frame.dcr_16,
        "T60": frame.dcr_60_endpoint,
    })
    for seed in range(5):
        out[f"DCR_s{seed}"] = rms(f"dcr_16_s{seed}", f"dcr_60_endpoint_s{seed}")
    return out


def reference(val, external_ids=None):
    """Return legacy validation scores, optional external scores and a source audit.

    Only the full legacy validation chart set determines scale constants. Single
    head columns pair readout seeds across scales, not independent encoder runs.
    """
    if val.split != "val" or len(val.ids) != COUNTS["val"]:
        raise ValueError("Expected the full legacy validation set")
    frame, checks = _branches("val")
    if set(val.ids) != set(frame.index):
        raise ValueError("Legacy validation charts and report disagree")
    frame = frame.loc[val.ids]
    means = frame.mean()
    if not np.isfinite(means).all() or (means <= 0).any():
        raise ValueError("Invalid legacy validation scale constants")
    audit = dict(val=checks, val_means=means.to_dict(), metadata=False, ratings=False,
                 DCR="16s 300k + 60s 300k", DCR250="16s 300k + 60s 250k",
                 pooling="five-head branch means, then validation-normalized RMS",
                 single_heads="paired readout seeds, same encoders, per-head validation means")
    external = None
    if external_ids is not None:
        ids = pd.Index(external_ids, name="beatmap_id")
        if ids.empty or not ids.is_unique or ids.isin(frame.index).any():
            raise ValueError("Expected distinct external chart IDs disjoint from validation")
        other, audit["test"] = _branches("test")
        if not ids.isin(other.index).all() or other.index.isin(frame.index).any():
            raise ValueError("Unmatched test charts")
        external = _pool(other.loc[ids], means)
    return _pool(frame, means), external, audit
