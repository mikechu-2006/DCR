"""A995, nocap and best-ACC pair filters at frozen HA50, train and val only."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as nocap  # noqa: E402
from scripts import cnn_sv35_gap_reversals as gap  # noqa: E402

p4, KEY = gap.p4, gap.KEY
CAP, FLOOR = np.log1p(-0.995), np.log1p(-0.90)
OUT = p4.RUN_DIR / "open_bounds" / "frozen.json"
# Pair types in order MM, MH, ML, HL, HH, LL. Each arm first restores records,
# recomputes n and then masks edges without redistributing the masked mass.
TYPES = ("MM", "MH", "ML", "HL", "HH", "LL")
ARMS = {
    "a995": ("M", ("MM",)),
    "nocap": ("MH", ("MM", "MH", "HH")),
    "high": ("MH", ("MM", "MH")),
    "low": ("ML", ("MM", "ML")),
    "all": ("MHL", TYPES),
    "paired": ("MHL", TYPES[:4]),
}


def classify(loss):
    loss = np.asarray(loss, dtype=float)
    return np.where(loss < CAP, "H", np.where(loss >= FLOOR, "L", "M"))


def restore(part):
    if part not in ("train", "val"):
        raise ValueError("Only train and val are used for the diagnostic")
    old = p4.load_records(part)
    filt = [("player_id", "in", old.player_id_base.unique().tolist())]
    dates = pd.read_parquet(gap.RAW, columns=["player_id", "timestamp"], filters=filt)
    first = dates.groupby("player_id").timestamp.min()
    del dates
    plays = pd.read_parquet(
        gap.RAW,
        columns=["player_id", "beatmap_id", "timestamp", "playcount_cur", "loss"],
        filters=filt + [("beatmap_id", "in", old.beatmap_id.unique().tolist())],
    )
    plays["player_seg"] = ((plays.timestamp - plays.player_id.map(first)) // pd.Timedelta(days=180)).astype(
        "int32"
    )
    plays = plays.rename(columns={"player_id": "player_id_base"})
    plays["n_plays"] = plays.groupby(KEY, sort=False).loss.transform("size")
    best = plays[plays.n_plays >= 2].sort_values(["loss", "timestamp", "playcount_cur"]).drop_duplicates(KEY)
    if not np.isfinite(best.loss).all():
        raise ValueError("Invalid best scores")
    best = best.assign(band=classify(best.loss)).reset_index(drop=True)
    for ref, allowed in ((old, "M"), (nocap.load_records(part), "MH")):
        recovered = best[best.band.isin(list(allowed))].set_index(KEY, verify_integrity=True)
        target = ref.set_index(KEY, verify_integrity=True)
        if len(target) != len(recovered):
            raise ValueError("Reconstructed cohort differs")
        for col in ("timestamp", "playcount_cur", "loss", "n_plays"):
            np.testing.assert_array_equal(recovered.loc[target.index, col], target[col])
    return best


def pair_blocks(groups):
    for start in range(0, len(groups), 256):
        yield np.concatenate(
            [ix[np.array(np.triu_indices(len(ix), 1))] for ix in groups[start : start + 256]], axis=1
        )


def summarize(rows, score):
    # Use the same record indices for all arms, including matching on one endpoint.
    segments = rows.groupby(KEY[:2], sort=False)
    sizes = {"MHL": segments.band.transform("size").to_numpy()}
    for bands in ("M", "MH", "ML"):
        sizes[bands] = rows.band.isin(list(bands)).groupby(segments.ngroup()).transform("sum").to_numpy()
    groups = [ix for ix in segments.indices.values() if len(ix) >= 2]
    n = sizes["MHL"]
    band = pd.Categorical(rows.band, categories=list("MHL")).codes
    # In the paired graph, M can meet everyone. H and L cannot meet their own band.
    degrees = {
        "paired": np.choose(band, [n - 1, sizes["ML"], sizes["MH"]]),
        "high": np.choose(band, [sizes["MH"] - 1, sizes["M"], np.zeros_like(n)]),
    }
    d = rows.beatmap_id.map(score).to_numpy()
    ell = rows.loss.to_numpy(float)
    if not np.isfinite(d).all():
        raise ValueError("Incomplete chart scores")
    account = rows.player_id_base.to_numpy()
    bins = np.array([[0, 1, 2], [1, 4, 3], [2, 3, 5]])
    names = [*ARMS, "paired_anchor", "high_anchor"]
    accounts, codes = np.unique(account, return_inverse=True)
    weight_by_account = {key: np.zeros(len(accounts)) for key in names}
    passed = ell <= np.log1p(-0.965)
    totals = {name: np.zeros(3) for name in names}
    raw_counts = {name: np.zeros(2) for name in ARMS}
    detail = {name: [] for name in names}
    for i, j in pair_blocks(groups):
        kind = bins[band[i], band[j]]
        dist = abs(d[i] - d[j])
        hard = np.where(d[i] > d[j], i, j)
        easy = np.where(d[i] > d[j], j, i)
        rev = (1 + np.sign(ell[easy] - ell[hard])) / 2
        for name in names:
            base = name.removesuffix("_anchor")
            bands, types = ARMS[base]
            keep = np.isin(kind, [TYPES.index(t) for t in types])
            a, b = i[keep], j[keep]
            if name == base:
                w = 2.0 / (sizes[bands][a] - 1)
                # A group of k records emits k choose 2 raw pairs before the mask.
                # The proportionality constant for a given arm cancels in the ratio.
                k = np.minimum(sizes[bands][a], 6)
                raw = w * (k * (k - 1) / 2)
                raw_counts[name] += [raw.sum(), raw @ (rev[keep] * (dist[keep] >= 6))]
            else:
                degree = degrees[base]
                w = 1.0 / degree[a] + 1.0 / degree[b]
            totals[name] += [len(a), w.sum(), np.sum(passed[a] ^ passed[b])]
            weight_by_account[name] += np.bincount(codes[a], weights=w, minlength=len(accounts))
            far = dist[keep] >= 5
            idx = np.flatnonzero(keep)[far]
            detail[name].append(
                pd.DataFrame(
                    dict(
                        account=account[i[idx]],
                        hard=hard[idx],
                        easy=easy[idx],
                        gap=dist[idx],
                        kind=kind[idx],
                        w=w[far],
                        rev=rev[idx],
                        wr=w[far] * rev[idx],
                    )
                )
            )
    out, tail, exposure = {}, {}, {}
    for name in names:
        pairs, weight, dan = totals[name]
        f = pd.concat(detail[name], ignore_index=True)
        t = tail[name] = f[f.gap >= 6]
        out[name] = dict(
            pairs=int(pairs),
            dan_pairs=int(dan),
            weight=weight,
            gap5_6=gap.describe(f[f.gap < 6]),
            gap6=gap.describe(t),
            per10k=1e4 * t.wr.sum() / weight,
        )
        if name in raw_counts:
            total, reversals = raw_counts[name]
            out[name]["per10k_retained_draws"] = 1e4 * reversals / total
        # Include accounts with no >=6 pair in the unconditional denominator.
        denom = pd.Series(weight_by_account[name], index=accounts)
        if name.endswith("_anchor"):
            np.testing.assert_allclose(weight, np.sum(degrees[name.removesuffix("_anchor")] > 0))
        np.testing.assert_allclose(denom.sum(), weight)
        exposure[name] = (
            pd.DataFrame(dict(w=denom, wr=t.groupby("account").wr.sum()))
            .fillna(0)
            .rename_axis("account")
            .reset_index()
        )
    stats = dict(bands=rows.band.value_counts().to_dict(), arms=out)
    t = tail["paired"]
    stats["components"] = {k: gap.describe(t[t.kind == i]) for i, k in enumerate(TYPES[:4])}
    a = tail["a995"]
    for key in ("hard", "easy"):
        stats[f"matched_{key}"] = gap.matched(a, t, key)
    cols = ["hard", "easy", "rev"]
    pd.testing.assert_frame_equal(
        a[cols].reset_index(drop=True), t.loc[t.kind == 0, cols].reset_index(drop=True)
    )
    stats["contrasts"] = {
        ref: dict(rate=gap.contrast(tail[ref], t), exposure=gap.contrast(exposure[ref], exposure["paired"]))
        for ref in ("a995", "nocap", "high", "all")
    }
    stats["anchor_contrast"] = gap.contrast(tail["high_anchor"], tail["paired_anchor"])
    stats["high_minus_nocap"] = gap.contrast(tail["nocap"], tail["high"])
    return stats


def main():
    sha = gap.ha.ext.sha(gap.RAW)
    if sha != nocap.manifest()["step0_sha256"]:
        raise ValueError("Different step0 source")
    ds = p4.evaluation("val")
    scores, hashes = gap.ha.load(ds, p4.ChartCache().frames)
    report = dict(step0_sha256=sha, ha50=hashes, draws=gap.DRAWS)
    val = dict(zip(ds.ids, scores["ensemble"], strict=True))
    # ha.load verifies all three train score hashes as well.
    train = pd.concat(
        [
            pd.read_csv(
                gap.ha.du.ROOT / "extension/50" / str(s) / "train_scores.csv", float_precision="round_trip"
            )
            .set_index("beatmap_id", verify_integrity=True)
            .score
            for s in range(3)
        ],
        axis=1,
    ).mean(axis=1, skipna=False)
    for part, scores in (("val", val), ("train", train)):
        report[part] = summarize(restore(part), scores)
        arms = report[part]["arms"]
        for arm, source in (("a995", p4), ("nocap", nocap)):
            expected = source.manifest()["coverage"][part]
            for field in ("pairs", "dan_pairs"):
                if arms[arm][field] != expected[field]:
                    raise ValueError("Pair count changed")
            np.testing.assert_allclose(arms[arm]["weight"], expected["comparable_records"])
        if part == "val":
            scores_series = np.array([scores[i] for i in ds.ids])
            diff = scores_series[ds.ib] - scores_series[ds.ia]
            mask = abs(diff) >= 6
            rev = np.where(diff > 0, 1 - ds.y, ds.y)
            np.testing.assert_allclose(
                arms["a995"]["gap6"]["rate"], np.average(rev[mask], weights=ds.weight[mask])
            )
        for name, rec in arms.items():
            print(
                part,
                name,
                rec["pairs"],
                rec["gap6"]["pairs"],
                rec["gap6"]["reversals"],
                rec["gap6"]["rate"],
                rec["per10k"],
                flush=True,
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
