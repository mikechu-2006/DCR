"""Independent label repeats on no-ceiling train and val only. Print aggregates only."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as p4  # noqa: E402

PARTS = ("val", "train")
CAP, FLOOR = np.log1p(-.995), np.log1p(-.90)
KEY = ["player_id_base", "player_seg", "beatmap_id"]
RAW = p4.ROOT / "data/processed/step0_full.parquet"


def selected(part):
    if part not in PARTS:
        raise ValueError("Development splits only")
    rows = p4.load_records(part)
    n = rows.groupby("player_id").player_id.transform("size")
    rows = rows.loc[(n >= 2) & (rows.n_plays >= 3)].copy()
    rows["weight"] = 2. / (n.loc[rows.index]-1)
    scores = []
    for seed in range(3):
        root = p4.RUN_DIR / "A" / str(seed)
        path = root / f"{part}_scores.csv"
        info = json.loads((root / "result.json").read_text())
        cfg = info["config"]
        if ((cfg["variant"], cfg["seed"], cfg["target"], cfg["protocol"]) != ("A", seed, 50, p4.PROTOCOL)
                or p4.history._sha256(path) != info["files"][path.name]):
            raise ValueError("Wrong frozen A scores")
        chart = pd.read_csv(path).set_index("beatmap_id", verify_integrity=True)
        scores.append(chart.score.loc[rows.beatmap_id].to_numpy())
    rows["score"] = np.mean(scores, axis=0)
    if not np.isfinite(rows.score).all():
        raise ValueError("Invalid A scores")
    return rows


def histories(rows):
    """Match the original 180-day windows; restrict scans before materializing scores."""
    source = ds.dataset(RAW, format="parquet")
    users = ds.field("player_id").isin(rows.player_id_base.unique())
    charts = ds.field("beatmap_id").isin(rows.beatmap_id.unique())

    def scan(columns, filt):
        for b in source.to_batches(columns=columns, filter=filt, batch_size=125000,
                                   batch_readahead=1, fragment_readahead=1, use_threads=False):
            if b.num_rows:
                yield b.to_pandas(use_threads=False)

    first = pd.concat([x.groupby("player_id").timestamp.min()
                       for x in scan(["player_id", "timestamp"], users)]).groupby(level=0).min()
    keys = pd.MultiIndex.from_frame(rows[KEY])
    fields = ["timestamp", "playcount_cur", "loss"]
    chunks = []
    for x in scan(["player_id", "beatmap_id", *fields], users & charts):
        elapsed = x.timestamp - x.player_id.map(first)
        index = pd.MultiIndex.from_arrays([x.player_id, elapsed // pd.Timedelta(days=180), x.beatmap_id])
        idx = keys.get_indexer(index)
        chunks.append(x.loc[idx >= 0, fields].assign(row=idx[idx >= 0]))
    plays = pd.concat(chunks, ignore_index=True).sort_values(["row", "timestamp", "playcount_cur"])
    g = plays.groupby("row", sort=True)
    np.testing.assert_array_equal(g.size(), rows.n_plays.to_numpy())
    np.testing.assert_array_equal(g.loss.min(), rows.loss.to_numpy())
    rank = g.cumcount().to_numpy()
    use = rank < 6
    out = np.full((len(rows), 6), np.inf)
    out[plays.row.to_numpy()[use], rank[use]] = plays.loss.to_numpy()[use]
    return out


def comparisons(rows, attempts, repeats):
    """Screen, repeat 1 and repeat 2 use disjoint attempts even for the same chart."""
    if repeats not in (1, 2):
        raise ValueError("Expected one or two plays per replicate")
    triple = attempts[:, :3*repeats].reshape(-1, repeats, 3).min(axis=1)
    keep = (rows.n_plays.to_numpy() >= 3*repeats) & (triple[:, 0] < FLOOR)
    x = rows.loc[keep].sort_values(["player_id", "beatmap_id"])
    trial = triple[x.index]
    sizes = x.groupby("player_id").size().to_numpy()
    pairs = [np.array(np.triu_indices(n, 1)) + start for n, start in zip(sizes, sizes.cumsum()-sizes) if n > 1]
    a, b = np.concatenate(pairs, axis=1)
    high = (trial[:, 0] < CAP).astype(int)
    signs = np.sign(trial[a, 1:]-trial[b, 1:])
    # Diagnostic only. If both inferred judgments were perfect, ignore the
    # artificial ordering by note count introduced by the pseudo-250.
    units = 6*(x.notes.to_numpy()[:, None]+1)*np.exp(trial[:, 1:])-1
    perfect = np.abs(units) < .005
    both = perfect[a] & perfect[b]
    tied = np.where(both, 0., signs)
    score = x.score.to_numpy()
    return pd.DataFrame(dict(account=x.player_id_base.to_numpy()[a], segment=x.player_id.to_numpy()[a],
                             w=x.weight.to_numpy()[a], high=high[a]+high[b], gap=abs(score[a]-score[b]),
                             flip=abs(signs[:, 0]-signs[:, 1])/2, tied=abs(tied[:, 0]-tied[:, 1])/2,
                             perfect=both.any(axis=1)))


def contrast(weights, errors, accounts):
    """Two-high minus zero-high with 2,000 paired account bootstrap draws."""
    idx = np.unique(accounts, return_inverse=True)[1]
    sums = np.array([np.bincount(idx, weights=v) for v in (*weights.T, *errors.T)]).T

    def delta(block):
        a, b, x, y = block.T
        return y/b - x/a

    rng = np.random.default_rng(20261219)
    with np.errstate(invalid="ignore"):
        draws = np.concatenate([delta(sums[rng.integers(len(sums), size=(50, len(sums)))].sum(axis=1))
                                for _ in range(40)])
    return np.r_[delta(sums.sum(axis=0)), np.nanquantile(draws, [.025, .975])].round(6).tolist()


def summarize(pairs):
    out = {}
    for h, x in pairs.groupby("high"):
        fields = ["flip", "tied", "perfect", "gap"]
        means = np.average(x[fields].astype(float), weights=x.w, axis=0)
        out[str(h)] = dict(pairs=len(x), accounts=x.account.nunique(), **dict(zip(fields, means.round(6))))
    # Same original record weights in the main contrast. As an additional
    # matched comparison, give each window with both groups one vote.
    z = pairs.loc[pairs.high != 1, ["account", "segment", "high", "w", "flip"]].copy()
    z["err"] = z.w*z.flip
    block = z.groupby(["account", "segment", "high"])[["w", "err"]].sum().unstack("high").fillna(0.)
    w, e = block.w.to_numpy(), block.err.to_numpy()
    acc = block.index.get_level_values("account").to_numpy()
    out["delta"] = contrast(w, e, acc)
    matched = (w > 0).all(axis=1)
    out.update(matched_windows=int(matched.sum()), matched_accounts=len(np.unique(acc[matched])))
    if matched.any():
        out["matched"] = contrast(np.ones_like(w[matched]), e[matched]/w[matched], acc[matched])
    return out


def main():
    rows = pd.concat([selected(part) for part in PARTS], ignore_index=True)
    rows["notes"] = rows.beatmap_id.map(p4.chart_table().notes)
    if not rows.notes.gt(0).all():
        raise ValueError("Missing note count")
    attempts = histories(rows)
    for part in PARTS:
        sub = rows[rows.split == part]
        for repeats in (2, 1):
            pairs = comparisons(sub.reset_index(drop=True), attempts[sub.index], repeats)
            for name, low, high in (("all", 0, np.inf), ("lt1", 0, 1), ("1to3", 1, 3), ("ge3", 3, np.inf)):
                mask = (pairs.gap >= low) & (pairs.gap < high)
                metrics = summarize(pairs if name == "all" else pairs[mask])
                print(json.dumps(dict(split=part, plays=3*repeats, group=name, **metrics),
                                 allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
