"""Sensitivity of direct paired SV evidence to sample choice, without saving identities."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv_twin_players as twins  # noqa: E402

OUT = twins.RUN / "sv_extreme"


def median_ci(gaps):
    # Conservative distribution-free order statistic interval for a population median.
    x = np.sort(np.asarray(gaps))
    k = int(binom.ppf(0.025, len(x), 0.5))
    if not k:
        return None
    return [float(x[k - 1]), float(x[-k])]


def independent_stats(p, mapping):
    r = twins.by_window(p, mapping)
    unique = p.drop_duplicates("player_id")
    diff = 100 * (unique.acc_flat - unique.acc_sv)
    allp = r["one_per_user"]
    allp["median_ci"] = median_ci(diff)
    allp["n_within_1pp"] = int((abs(diff) <= 1).sum())
    allp["n_over_5pp"] = int((diff >= 5).sum())
    allp["n_over_10pp"] = int((diff >= 10).sum())
    allp["both_pass"] = int(
        ((unique.acc_sv >= 0.965) & (unique.acc_flat >= 0.965)).sum()
    )
    allp["both_fail"] = int(((unique.acc_sv < 0.965) & (unique.acc_flat < 0.965)).sum())
    for item in r["by_twin"]:
        same = p[p.sv == item["sv"]]
        item["median_ci"] = median_ci(100 * (same.acc_flat - same.acc_sv))
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path)
    args = parser.parse_args()
    _, mapping, ids = twins.get_twins()
    plays = twins.verified_plain(twins.get_plays(ids), ids, args.sql_dir)
    p = twins.matches(plays, mapping)
    dev = pd.read_parquet(
        twins.DATA / "processed/cnn_p4_fixed180_a995_s1.parquet",
        filters=[("split", "in", ["train", "val"])],
        columns=["player_id_base", "beatmap_id", "timestamp", "split"],
    )
    common = dev[dev.beatmap_id.isin(ids)].rename(
        columns={"player_id_base": "player_id"}
    )
    assert common.merge(plays, on=twins.KEY).shape[0] > 0
    p = p[p.days <= 30]
    # Removing everyone in P4 validation from this auxiliary evidence check
    # protects against counting the validation participants' own achievements.
    exclude = p.player_id.isin(dev.loc[dev.split == "val", "player_id_base"])
    any_dev = p.player_id.isin(dev.player_id_base)
    cohorts = {
        "all": p,
        "outside_val": p[~exclude],
        "outside_dev": p[~any_dev],
        "same_day": p[p.days <= 1],
        "sv_first": p[p.timestamp_sv < p.timestamp_flat],
        "flat_first": p[p.timestamp_sv > p.timestamp_flat],
        "near": p[p.acc_flat.between(0.9, 0.995) & p.acc_sv.between(0.9, 0.995)],
    }
    result = {key: independent_stats(rows, mapping) for key, rows in cohorts.items()}
    reference = json.loads((OUT / "twin_players.json").read_text())["plain_stable"][
        "windows"
    ]["30d"]
    assert result["all"]["pairs"] == reference["pairs"]
    (OUT / "paired_sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result.items():
        a = r["one_per_user"]
        print(
            name,
            a["users"],
            a["sv_lower"],
            round(a.get("gap_median", 0), 3),
            a["median_ci"],
            a["only_flat"],
            a["only_sv"],
            r["holm_significant"],
        )


if __name__ == "__main__":
    main()
