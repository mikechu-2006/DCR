"""Train-only audit of fail and exit locations against seed-0 H60 local scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4
from scripts import cnn_sv35_failtimes_audit as hist
from scripts import cnn_sv35_train as train

OUT = p4.RUN_DIR / "exit_audit"


def tables(charts):
    h = {b"'fail'": {}, b"'exit'": {}}
    keep = set(charts.index)
    with hist.SEPT.open("rb") as f:
        for line in f:
            if not line.startswith(b"INSERT INTO"):
                continue
            _, sep, data = line.rstrip().partition(b" VALUES (")
            if not sep or not data.endswith(b");"):
                raise ValueError("Unexpected format")
            for row in data[:-2].split(b"),("):
                key, kind, data = row.split(b",", 2)
                key = int(key)
                if key not in keep:
                    continue
                c = np.fromstring(data, sep=",", dtype=np.int64)
                if c.size != 100 or c.min() < 0 or key in h[kind]:
                    raise ValueError(key)
                h[kind][key] = c
    zero = np.zeros(100, dtype=np.int64)
    return [np.stack([d.get(k, zero) for k in charts.index]) for d in h.values()]


@torch.inference_mode()
def local(ids, charts, meta):
    torch.set_num_threads(3)
    root = p4.RUN_DIR / "length"
    folder = root / "0/H60"
    stats = json.loads((root / "stats.json").read_text())
    cfg = json.loads((folder / "config.json").read_text())
    if (
        cfg["protocol"] != p4.PROTOCOL
        or cfg["sv"]
        or cfg["od_input"] != "head"
        or cfg["arm"] != "H60"
        or cfg["seed"] != 0
    ):
        raise ValueError("Unexpected checkpoint")
    state, _ = train.rf.load_checkpoint(folder, cfg)
    model = train.NoSV("H60", 0, stats).eval()
    model.load_state_dict(state)
    cache = p4.ChartCache()
    scale = stats["scaler"]
    local_scores, counts, scores = [], [], []
    start = time.monotonic()
    for j, k in enumerate(ids):
        seconds = float(meta.at[k, "total_length"])
        x, _, p, n = cache.batch([k])
        od = torch.tensor(
            [(charts.at[k, "od"] - scale["mean"]) / scale["std"]], dtype=x.dtype
        )
        score, info = model(x, od, p, n, return_details=True)
        r = info["r"][0].numpy()
        weight = p[0].numpy()
        bins = np.clip((np.arange(len(r)) * 2 / seconds).astype(int), 0, 99)
        hit = np.bincount(bins, weight, minlength=100)
        if hit.sum() != charts.at[k, "notes"]:
            raise ValueError("Onset count mismatch")
        # Local difficulty averaged at note tokens. Empty bins excluded in correlations.
        value = np.bincount(bins, r * weight, minlength=100) / np.maximum(hit, 1)
        scores.append(score.item())
        local_scores.append(value)
        counts.append(hit)
        if (j + 1) % 20 == 0 or j == 0:
            print(
                "forward",
                j + 1,
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    return dict(ids=ids, scores=scores, local=local_scores, counts=counts)


def scan(size):
    charts = p4.chart_table().query("split == 'train'").sort_index()
    meta = hist.meta("1k").loc[charts.index]
    if not meta.checksum.equals(charts.checksum):
        raise ValueError("Chart revision mismatch")
    fail, ex = tables(charts)
    eligible = (fail.sum(1) >= 100) & (ex.sum(1) >= 100)
    ids = np.random.default_rng(20261218).choice(
        charts.index[eligible], size, replace=False
    )
    print("Eligible", eligible.sum(), flush=True)
    data = local(ids, charts, meta)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"h60_{size}.npz"
    np.savez_compressed(path, **data)
    return path


def slopes(x, y, d):
    """Conditional correlation among non-empty interior bins of each chart."""
    idx = np.arange(10, 90)
    idx = idx[d[idx] > 0]
    if len(idx) < 20:
        raise ValueError("Too few occupied bins")
    blocks = np.eye(10)[idx // 10]
    t = (idx % 10) / 10
    density = rankdata(np.stack([d[idx + j] for j in (-1, 0, 1)], 1), axis=0)
    current = np.column_stack([blocks, t, density])
    values = rankdata(np.column_stack([x[idx], y[idx], d[idx]]), axis=0)

    def corr(v):
        den = np.linalg.norm(v, axis=0)
        if min(den) < 1e-8:
            return np.nan
        return float((v[:, 0] @ v[:, 1]) / den.prod())

    def residual(m, v):
        return v - m @ np.linalg.lstsq(m, v, rcond=None)[0]

    z = values - values.mean(axis=0)
    partial = residual(current, z[:, :2])
    # Use non-empty bins only. Report same-chart rank correlations and partial correlations.
    return dict(
        rank=corr(z[:, :2]),
        density=corr(z[:, 1:]),
        progress=corr(residual(current[:, :-3], z[:, :2])),
        adjusted=corr(partial),
        shifted=corr(np.stack([np.roll(partial[:, 0], 20), partial[:, 1]], 1)),
    )


def intervals(ids, group, x):
    idx = pd.factorize(group.loc[ids])[0]
    rng = np.random.default_rng(20261218)
    z = np.bincount(idx, weights=x.fillna(0))
    n = np.bincount(idx, weights=x.notna().astype(int))
    draws = rng.integers(0, len(n), (3000, len(n)))
    v = z[draws].sum(1) / n[draws].sum(1)
    return [int(x.count()), x.mean(), *np.quantile(v, [0.025, 0.975])]


def summary(size):
    charts = p4.chart_table().query("split == 'train'").sort_index()
    fail, ex = tables(charts)
    eligible = (fail.sum(1) >= 100) & (ex.sum(1) >= 100)
    probe = np.load(OUT / f"h60_{size}.npz")
    ids = probe["ids"]
    np.testing.assert_array_equal(
        ids,
        np.random.default_rng(20261218).choice(
            charts.index[eligible], size, replace=False
        ),
    )
    print("families", charts.loc[ids].beatmapset_id.nunique())
    meta = hist.meta("1k").loc[charts.index]
    notes = np.stack(
        [hist.density(i, charts.loc[i], meta.at[i, "total_length"]) for i in ids]
    )
    refs = pd.read_csv(p4.RUN_DIR / "seeds/0/baseline/train_scores.csv").set_index(
        "beatmap_id"
    )
    print(
        "H60 full score vs BF16 MAE, correlation",
        np.mean(np.abs(probe["scores"] - refs.loc[ids].score)),
        np.corrcoef(probe["scores"], refs.loc[ids].score)[0, 1],
    )
    print(
        "note agreement exact vs rounded",
        1 - abs(notes - probe["counts"]).sum() / (2 * notes.sum()),
    )
    print("all chart totals", fail.sum(), ex.sum(), ex.sum() / (fail + ex).sum())
    for kind, raw in (("fail", fail), ("exit", ex)):
        dec = raw.reshape(len(raw), 10, 10).sum(2)
        dec = dec[dec.sum(1) > 0]
        print(
            kind,
            dec.shape[0],
            "event",
            dec.sum(0) / dec.sum(),
            "chart",
            (dec / dec.sum(1, keepdims=True)).mean(0),
        )
        target = raw[charts.index.get_indexer(ids)]
        result = pd.DataFrame(
            [
                slopes(h, y, d)
                for h, y, d in zip(probe["local"], target, probe["counts"])
            ]
        )
        for k in result.columns:
            print(kind, k, *intervals(ids, charts.beatmapset_id, result[k]))
        # Interior exposure t is held fixed. Outcome t+1 or t+2 is still within the chart.
        for lag in (1, 2):
            shifted = np.roll(target, -lag, axis=1)
            adjusted = pd.Series(
                [
                    slopes(h, y, d)["adjusted"]
                    for h, y, d in zip(probe["local"], shifted, probe["counts"])
                ]
            )
            print(
                kind,
                "outcome lag",
                lag,
                *intervals(ids, charts.beatmapset_id, adjusted),
            )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--size", type=int, default=160)
    args.add_argument("--reuse", action="store_true")
    opt = args.parse_args()
    if not opt.reuse:
        scan(opt.size)
    summary(opt.size)
