"""Label-free planning for inner double-cold validation. Never assign or write a new split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.step1_p4_split import _stratified  # noqa: E402


def size(index, mask):
    return int(np.count_nonzero(np.bincount(index[mask])))


def audit(repeats=30):
    if repeats <= 0:
        raise ValueError("Invalid number of repetitions")
    source = ROOT / "data/processed"
    ids = pd.read_csv(ROOT / "manifests/report_charts.csv.gz", usecols=["beatmap_id"])
    meta = pd.read_csv(source / "beatmap_meta_full.csv", usecols=["beatmap_id", "beatmapset_id"])
    ids = ids.merge(meta, on="beatmap_id", how="left", validate="1:1")
    if ids.beatmapset_id.isna().any() or (ids.beatmapset_id <= 0).any():
        raise ValueError("Missing mapset")
    data = pd.read_parquet(source / "step1_h4c_fixed180_a995_split.parquet",
                           columns=["player_id_base", "player_id", "beatmap_id", "split"])
    df = data.merge(ids, on="beatmap_id", validate="m:1")
    if df.duplicated(["player_id", "beatmap_id"]).any():
        raise ValueError("Duplicate records")
    test = df[df.split == "test"]
    df = df[df.split.isin(["train", "val"])].reset_index(drop=True)
    for col in ("beatmap_id", "beatmapset_id", "player_id_base"):
        if np.intersect1d(test[col].unique(), df[col].unique()).size:
            raise ValueError(f"Outer test overlaps {col}")
    account, segment, chart, family = (pd.factorize(df[k], sort=True)[0] for k in
                                       ("player_id_base", "player_id", "beatmap_id", "beatmapset_id"))
    na, nf = account.max()+1, family.max()+1
    activity = np.bincount(account)
    popularity = df.groupby("beatmapset_id", sort=True).player_id_base.nunique().to_numpy()
    orig = (df.split == "train").to_numpy()

    def exposure(n, useful, budget=300000):
        # n_s/R draws a player segment, then k_s = min(n_s,6) different rows.
        # Use a fixed number of draws giving expected exposure near budget.
        nsel = n[n >= 2].astype(float)
        k = np.minimum(nsel, 6.)
        seg_prob = nsel / nsel.sum()
        m = k*(k-1)/2
        available = nsel*(nsel-1)/2
        draws = int(round(budget / (seg_prob @ m)))
        def touched(q):
            return -np.expm1(draws*np.log1p(-q))
        column = chart[useful]
        row_probs = np.minimum(n[segment[useful]], 6) / nsel.sum()
        pc = np.bincount(column, weights=row_probs)
        return dict(draws=draws, unique_pairs=float(available @ touched(seg_prob*m/available)),
                    charts_seen=float(touched(pc).sum()), segments_seen=float(touched(seg_prob).sum()),
                    rows_seen=float(touched(row_probs).sum()))

    def counts(mask, training=False):
        n = np.bincount(segment[mask], minlength=segment.max()+1)
        useful = mask & (n[segment] >= 2)
        # Under record weighting each eligible row receives equal total
        # incident pair weight. Concentration here is descriptive only.
        def concentration(index):
            weights = np.bincount(index[useful]).astype(float)
            return float(weights.sum()**2 / (weights @ weights))
        additional = exposure(n, useful) if training else {}
        return dict(rows=int(mask.sum()), eligible_rows=int(useful.sum()), segments=int((n >= 2).sum()),
                    pairs=int((n @ (n-1))//2), accounts=size(account, mask),
                    usable_accounts=size(account, useful), charts=size(chart, mask),
                    kish_accounts=concentration(account), kish_sets=concentration(family),
                    usable_charts=size(chart, useful), sets=size(family, mask), usable_sets=size(family, useful),
                    **additional)

    def overlap(key, a, b):
        return int(((np.bincount(key[a], minlength=key.max()+1) > 0)
                    & (np.bincount(key[b], minlength=key.max()+1) > 0)).sum())

    def eligible(mask):
        n = np.bincount(segment[mask], minlength=segment.max()+1)
        return mask & (n[segment] >= 2)

    shared = {}
    for mode, (a, b) in {"all": (orig, ~orig), "eligible": (eligible(orig), eligible(~orig))}.items():
        shared[mode] = {key: overlap(index, a, b) for key, index in
                        (("account", account), ("segment", segment), ("chart", chart), ("set", family))}
        from_train = (np.bincount(family[a], minlength=nf) > 0)[family]
        from_player = (np.bincount(account[a], minlength=na) > 0)[account]
        shared[mode].update(val_charts_with_train_siblings=size(chart, b & from_train),
                            val_rows_with_train_accounts=int((b & from_player).sum()),
                            val_rows_with_train_siblings=int((b & from_train).sum()))
    result = dict(current=dict(train=counts(orig, True), val=counts(~orig), overlap=shared),
                  dev_rows=len(df), test_rows_checked=len(test), repeats=repeats, splits={})
    # Cross-check the approximation with the archived chart IDs only.
    observed = {}
    for seed in range(3):
        path = ROOT / f"runs/cnn_history/{seed}/schedule.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as sampled:
                observed[seed] = int(np.unique(sampled["ids"]).size)
    result["current"]["observed_charts"] = observed
    if len(df) != 446045 or len(test) != 102782 or (
            result["current"]["train"]["pairs"], result["current"]["val"]["pairs"]) != (9147289, 96098):
        raise ValueError("Unexpected fixed180 development cohort")
    # The existing validation charts can be retained without ever moving an
    # old validation observation into training. Remove their siblings from train.
    original_sets = (np.bincount(family[~orig], minlength=nf) > 0)[family]
    result["current"]["purge_sets_only_train"] = counts(orig & ~original_sets)
    for player_share, set_share in ((.2, None), (.1, .1), (.2, .2), (.2, .25), (.25, .2), (.25, .25),
                                    (.3, .2), (.35, .15), (.4, .2), (.3, .3), (.4, .4)):
        samples = []
        for seed in range(1, repeats+1):
            pval = ~_stratified(np.arange(na), activity, 1-player_share, 2*seed+1, 5)[account]
            if set_share is None:
                train, val = ~pval & ~original_sets, pval & ~orig
            else:
                fval = ~_stratified(np.arange(nf), popularity, 1-set_share, 2*seed+2, 5)[family]
                train, val = ~pval & ~fval, pval & fval
            if overlap(account, train, val) or overlap(family, train, val) or np.any(train & val):
                raise ValueError("Double-cold split failure")
            samples.append(dict(train=counts(train, True), val=counts(val)))
        name = f"{player_share:g}/" + ("existing" if set_share is None else f"{set_share:g}")
        result["splits"][name] = {
            part: {key: np.quantile([item[part][key] for item in samples], [.1, .5, .9]).tolist()
                   for key in samples[0][part]} for part in ("train", "val")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(audit(args.repeats), indent=2))
