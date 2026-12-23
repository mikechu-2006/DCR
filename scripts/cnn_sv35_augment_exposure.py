"""Train-only replay of HA's three sampling streams through four extra joint stages."""

from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_seed_coverage import (  # noqa: E402
    OUT as ARCHIVE,
    SEEDS,
    TrainingSet,
    p4,
    plan_digest,
)

OUT = p4.RUN_DIR / "equiv" / "extension" / "exposure.json"
BUDGETS = (300000, 500000, 700000, 900000, 1100000)


class Replay(TrainingSet):
    """Keep only the index used by trace, pair_key and expected, not every pair."""

    def __init__(self, rows):
        rows = rows.sort_values(["player_id", "beatmap_id"])
        rows = rows[rows.groupby("player_id").player_id.transform("size") > 1]
        self.chart_ids, self.chart = np.unique(rows.beatmap_id, return_inverse=True)
        self.loss = rows.loss.to_numpy(np.float64)
        self.sizes = rows.groupby("player_id").size().to_numpy()
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.period = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.counts = self.sizes * (self.sizes - 1) // 2
        self.first = np.cumsum(self.counts) - self.counts
        train = p4.manifest()["coverage"]["train"]
        self.nr, self.np = train["comparable_records"], train["pairs"]
        if len(self.chart) != self.nr or self.counts.sum() != self.np:
            raise ValueError("Unexpected train denominators")

    def measure(self, records, pairs):
        per_period = np.add.reduceat(pairs, self.first, dtype=np.int64)
        r, p = int(records.sum()), int(per_period.sum())
        return dict(
            records=r,
            pairs=p,
            record=r / self.nr,
            pair=p / self.np,
            pair_mass=float(per_period @ (2.0 / (self.sizes - 1))) / self.nr,
        )


def schedule(rows, seed):
    root = p4.RUN_DIR

    def config(path):
        cfg = json.loads((root / path / "result.json").read_text())["config"]
        if cfg["seed"] != seed or cfg["protocol"] != p4.PROTOCOL:
            raise ValueError(f"Wrong archive for {path}")
        return cfg

    solo = config(f"seedmerge/continue/solo{seed}")
    locked = p4.manifest()["plans"][str(seed)]
    warm, end = locked["warm"][0], locked["end"][0]
    step = solo["steps"]
    stops = [end + i * step for i in range(len(BUDGETS))]
    plan = p4.history.sample_plan(rows, seed, budget=60 * stops[-1])[: stops[-1]]
    if step != end - warm or plan_digest(plan[:end]) != locked["sha256"]:
        raise ValueError("Unexpected stage length or original plan")
    for stage, a, b in (("warm", 0, warm), ("joint", warm, end)):
        ha = config(f"equiv/HA/{seed}/{stage}")
        if (ha["offset"], ha["steps"], ha["schedule"], ha["plan"]) != (
            a,
            b - a,
            locked["sha256"],
            plan_digest(plan[a:b]),
        ):
            raise ValueError(f"HA {seed} {stage} differs from replay")
    extra = plan[end : stops[1]]
    if solo["sha"] != plan_digest(extra) or solo["additional"] != sum(
        len(batch[3]) for batch in extra
    ):
        raise ValueError(f"Fresh extension {seed} differs from solo archive")
    return plan, stops


def series(actual, expected):
    def increments(values):
        return [
            {k: v - (values[i - 1][k] if i else 0) for k, v in row.items()}
            for i, row in enumerate(values)
        ]

    return dict(
        replay=actual,
        new=increments(actual),
        expected=expected,
        expected_new=increments(expected),
    )


def main():
    rows = p4.load_records("train")
    data = Replay(rows)
    counts = pd.read_csv(ARCHIVE / "counts.csv").set_index(["stage", "seed"])
    unions = pd.read_csv(ARCHIVE / "unions.csv").set_index(["stage", "key"])
    union_r = np.zeros((len(BUDGETS), data.nr), bool)
    union_p = np.zeros((len(BUDGETS), data.np), bool)
    runs = {}
    archived = ("total", "total_fresh")
    for seed in SEEDS:
        plan, stops = schedule(rows, seed)
        trace = data.trace(plan, seed)
        seen_r, seen_p = np.zeros(data.nr, bool), np.zeros(data.np, bool)
        actual, stages = [], []
        views, start = 0, 0
        for i, stop in enumerate(stops):
            _, records, a, b, _ = (
                np.concatenate(v) for v in zip(*islice(trace, stop - start))
            )
            seen_r[records] = True
            seen_p[data.pair_key(a, b)] = True
            union_r[i] |= seen_r
            union_p[i] |= seen_p
            views += len(a)
            obs = data.measure(seen_r, seen_p)
            if i < len(archived):
                old = counts.loc[(archived[i], seed)]
                np.testing.assert_allclose(
                    [stop, views, obs["records"], obs["pairs"], obs["pair_mass"]],
                    old[["steps", "views", "record", "pair", "pair_mass"]],
                    atol=1e-12,
                    rtol=0,
                )
            actual.append(obs)
            stages.append(
                dict(
                    steps=stop,
                    views=views,
                    new_views=len(a),
                    stage_sha256=plan_digest(plan[start:stop]),
                )
            )
            start = stop
        runs[seed] = dict(
            stages=stages, **series(actual, [data.expected(4 * s) for s in stops])
        )
        del trace, plan

    union = [data.measure(r, p) for r, p in zip(union_r, union_p)]
    for stage, obs in zip(archived, union):
        np.testing.assert_allclose(
            [obs["records"], obs["pairs"], obs["pair_mass"]],
            [
                unions.at[(stage, "record"), "union"],
                unions.at[(stage, "pair"), "union"],
                unions.at[(stage, "pair"), "union_mass"],
            ],
            atol=1e-12,
            rtol=0,
        )

    def means(field):
        return [
            {k: float(np.mean([r[k] for r in block])) for k in block[0]}
            for block in zip(*(run[field] for run in runs.values()))
        ]

    draws = [
        4 * sum(s["steps"] for s in group)
        for group in zip(*(run["stages"] for run in runs.values()))
    ]
    report = dict(
        protocol=p4.PROTOCOL,
        split="train",
        comparable_records=data.nr,
        unique_pairs=data.np,
        pair_definition="Two distinct records from the same player-period, unordered",
        pair_mass="Share of full train weight, each unique pair counted once at 2/(n-1)",
        expected_method="Independent period draws with fixed step counts, ignoring stopping",
        verification="HA prefix and solo extension plan hashes, old 300k/500k counts and unions",
        nominal_views=BUDGETS,
        seeds=runs,
        mean=series(means("replay"), means("expected")),
        union=series(union, [data.expected(d) for d in draws]),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name in ("mean", "union"):
        for i, budget in enumerate(BUDGETS):
            print(
                name,
                budget,
                *(
                    tuple(
                        round(report[name][f][i][k] * 100, 3)
                        for k in ("record", "pair", "pair_mass")
                    )
                    for f in ("replay", "new")
                ),
            )


if __name__ == "__main__":
    main()
