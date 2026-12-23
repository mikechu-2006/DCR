"""Train-only check of the location of failures in two local osu! dumps.

Run python -B scripts/cnn_sv35_failtimes_audit.py from the repository root.
No scores from validation/test, downloads, training or output files are needed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import tarfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4  # noqa: E402

DATA = p4.ROOT / "data"
NAME = "osu_beatmap_failtimes.sql"
SEPT = DATA / "raw/extracted/2026_09_01_performance_mania_top_1000" / NAME
NOV = DATA / "raw/2026_11_05_performance_mania_random_10000.tar.bz2"
NOTES = re.compile(rb"(?m)^\s*\d+,\d+,(-?\d+),")
MIDDLE = slice(10, 90)


def failures(stream, allowed):
    values = {}
    for line in stream:
        if not line.startswith(b"INSERT INTO"):
            continue
        _, sep, records = line.rstrip().partition(b" VALUES (")
        if not sep or not records.endswith(b");"):
            raise ValueError("Unexpected SQL statement")
        for row in records[:-2].split(b"),("):
            key, kind, counts = row.split(b",", 2)
            if kind != b"'fail'" or (key := int(key)) not in allowed:
                continue
            v = np.fromstring(counts, sep=",", dtype=np.int64)
            if key in values or len(v) != 100 or v.min() < 0:
                raise ValueError(f"Unexpected failure histogram for {key}")
            values[key] = v
    if not values:
        raise ValueError("No training histograms")
    return values


def november(ids):
    with tarfile.open(NOV, "r|bz2", bufsize=1024**2) as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name == NAME:
                with archive.extractfile(member) as f:
                    return failures(f, ids)
    raise FileNotFoundError(NAME)


def meta(tag):
    return pd.read_csv(DATA / f"processed/beatmap_meta_{tag}.csv").set_index(
        "beatmap_id", verify_integrity=True
    )


def density(key, chart, seconds):
    """Experimental alignment from audio zero to the dump's total_length."""
    raw = (DATA / f"osu_cache/{key}.osu").read_bytes()
    if hashlib.md5(raw).hexdigest() != chart.checksum or seconds <= 0:
        raise ValueError(f"Invalid chart or duration for {key}")
    ts = np.fromiter(map(int, NOTES.findall(raw.split(b"[HitObjects]")[-1])), float)
    if ts.size != chart.notes:
        raise ValueError(f"Wrong onset count for {key}")
    indices = np.clip((100 * ts / (seconds * 1000)).astype(int), 0, 99)
    return np.bincount(indices, minlength=100)


def top_fifth(x, width):
    """Select exactly 20% of each block, sharing weight equally across ties."""
    z = x.reshape(-1, width)
    k = width // 5
    cut = np.sort(z, axis=1)[:, -k, None]
    high, tie = z > cut, z == cut
    selected = high + tie * ((k - high.sum(1, keepdims=True)) / tie.sum(1, keepdims=True))
    np.testing.assert_allclose(selected.sum(1), k)
    return selected.reshape(x.shape)


def spearman(x, y):
    def normalize(values):
        ranks = rankdata(values, axis=1)
        ranks -= ranks.mean(1, keepdims=True)
        sd = ranks.std(1, keepdims=True)
        return ranks / np.where(sd > 0, sd, np.nan)
    return np.nanmean((normalize(x) * normalize(y)).mean(1))


def compare(old, new, notes):
    if old.shape != new.shape or old.shape != notes.shape or (new < old).any():
        raise ValueError("Snapshots not aligned or counts decreased")
    inc = new - old
    a, b, d = (v[:, MIDDLE] for v in (old, inc, notes))
    print("matched charts, additional failures", len(old), inc.sum())
    print("mean within-chart Spearman, onset count vs September failures", spearman(d, a))
    print("threshold  charts  rho  width  old  density  rotated_old  old_beats_density")
    for minimum in (10, 50, 100, 200):
        keep = (inc.sum(1) >= minimum) & (b.sum(1) > 0)
        mass = b[keep] / b[keep].sum(1, keepdims=True)
        rho = spearman(a[keep], b[keep])
        for width in (80, 10):
            hits = [
                (top_fifth(x[keep], width) * mass).sum(1)
                for x in (a, d, np.roll(a, 20, axis=1))
            ]
            print(minimum, keep.sum(), round(rho, 6), width,
                  *(round(x.mean(), 6) for x in hits),
                  round(np.mean(hits[0] > hits[1] + 1e-12), 6))


def main():
    charts = p4.chart_table().query("split == 'train'")
    train = p4.load_records("train")
    train = train[train.groupby("player_id").beatmap_id.transform("size") >= 2]
    n = train.groupby("beatmap_id").player_id_base.nunique()
    print("comparable charts, median players, <=5 players, record share",
          len(n), n.median(), (n <= 5).sum(), (train.beatmap_id.map(n) <= 5).mean())
    with SEPT.open("rb") as stream:
        old = failures(stream, set(charts.index))
    counts = np.array([v.sum() for v in old.values()])
    print("train charts, positive charts, total, median among positive, >=100",
          len(charts), (counts > 0).sum(), counts.sum(), np.median(counts[counts > 0]),
          (counts >= 100).sum())
    sept, nov = meta("1k"), meta("20261105")
    ids = sorted(k for k, v in old.items() if v.sum() >= 100 and k in sept.index
                 and k in nov.index and sept.at[k, "checksum"] == nov.at[k, "checksum"]
                 == charts.at[k, "checksum"])
    new = november(set(ids))
    ids = [k for k in ids if k in new]
    notes = [density(k, charts.loc[k], sept.at[k, "total_length"]) for k in ids]
    compare(np.stack([old[k] for k in ids]), np.stack([new[k] for k in ids]),
            np.stack(notes))


if __name__ == "__main__":
    main()
