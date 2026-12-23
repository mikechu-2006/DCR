"""Per-chart conditional test of Constant Speed use, without any score outcome.

For each person use the earliest calendar month in which the target and at
least one OTHER constant-speed reference chart were both observed. Condition
on that person's number of charts played with CS in this pool. Under
exchangeable choices in the pool, target CS has probability K/(N+1).
Independent player draws then give a Poisson-binomial upper tail.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv_behavior as behavior  # noqa: E402

OUT = behavior.OUT


def upper(probs, count):
    """Exact P(sum of independent Bernoullis >= count)."""
    p = np.asarray(probs)
    if count <= 0:
        return 1.0
    if count > len(p):
        return 0.0
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probability")
    dist = np.zeros(count + 1)
    dist[0] = 1.0
    for q in p[p > 0]:
        dist[-1] += q * dist[-2]
        dist[1:-1] = (1 - q) * dist[1:-1] + q * dist[:-2]
        dist[0] *= 1 - q
    return float(min(1.0, dist[-1]))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)).clip(0, 1)
    return adjusted[np.argsort(order)]


def test(monthly, features):
    flat = (features.sv_range == 0) & (features.pulses <= 1)
    frame = monthly.sort_values("month", kind="stable").copy()
    control = frame.beatmap_id.isin(features.index[flat])
    ident = [frame.user, frame.month]
    n = control.groupby(ident).transform("sum") - control.astype(int)
    cs_control = frame.cs & control
    k = cs_control.groupby(ident).transform("sum") - cs_control.astype(int)
    frame["prob"] = (k + frame.cs.astype(int)) / (n + 1)
    frame = frame.loc[n > 0].drop_duplicates(["user", "beatmap_id"])
    pools = frame.groupby("beatmap_id")
    counts = pools.agg(
        matched=("user", "size"), used=("cs", "sum"), expected=("prob", "sum")
    )
    table = features[["split", "big_active_rate"]].join(counts).fillna(0)
    table["p"] = 1.0
    for bid in table.index[table.used > 0]:
        table.loc[bid, "p"] = upper(
            pools.get_group(bid).prob.to_numpy(), int(table.loc[bid, "used"])
        )
    table["holm_all"] = holm(table.p)
    high = table.big_active_rate >= 4
    table.loc[high, "holm_high"] = holm(table.p[high])
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path)
    args = parser.parse_args()
    f = pd.read_csv(behavior.RUN / "sv_filter/features.csv", index_col="beatmap_id")
    assert f.index.is_unique and f.split.value_counts().to_dict() == dict(
        train=10993, val=2113
    )
    data = behavior.load_scores(f, args.sql_dir)[["date", "cs", "beatmap_id", "user"]]
    month = data.date.dt.to_period("M")
    monthly = (
        data.assign(month=month)
        .groupby(["user", "month", "beatmap_id"], as_index=False)
        .cs.max()
    )
    t = test(monthly, f)
    t.to_csv(OUT / "choice.csv")
    result = {}
    for name, table in [
        ("all", t),
        ("high", t[t.big_active_rate >= 4]),
        ("flat", t[(f.pulses <= 1) & (f.sv_range == 0)]),
    ]:
        result[name] = dict(
            charts=len(table),
            matched=int((table.matched > 0).sum()),
            used=int((table.used > 0).sum()),
            nominal=int((table.p < 0.05).sum()),
            holm_all=int((table.holm_all < 0.05).sum()),
            holm_high=int((table.holm_high < 0.05).sum()),
        )
    (OUT / "choice_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    print(t.sort_values("p").head(10).to_string())


if __name__ == "__main__":
    main()
