"""Audit the H60 validation NLL jump with fixed pairs and weights.

Rebuild pairs from P4 val records independently of the main evaluator.
Uses scores and chart counts only. Nothing here constructs a new split.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from dcr.cnn_dan_eval import target_set  # noqa: E402

RUN = ROOT / "runs/cnn_p4"
OUT = RUN / "sv_const_audit"


def fit(margin, weight):
    res = minimize_scalar(
        lambda beta: weight @ np.logaddexp(0, -margin * beta),
        bounds=(0, 10),
        method="bounded",
        options={"xatol": 1e-11},
    )
    assert res.success
    return res.x


def main():
    rows = pd.read_parquet(
        ROOT / "data/processed/cnn_p4_fixed180_a995_s1.parquet",
        filters=[("split", "==", "val")],
        columns=["player_id", "player_id_base", "beatmap_id", "loss"],
    )
    rows["n"] = rows.groupby("player_id").beatmap_id.transform("size")
    passed = rows.loss <= np.log1p(-0.965)
    pairs = rows[~passed].merge(
        rows[passed],
        on=["player_id", "player_id_base", "n"],
        suffixes=("_failed", "_passed"),
    )
    assert len(pairs) == 43524 and (pairs.loss_failed > pairs.loss_passed).all()
    fail, success = pairs.beatmap_id_failed, pairs.beatmap_id_passed
    weights = 2 / (pairs.n.to_numpy() - 1)
    weights /= weights.sum()
    meta = pd.read_csv(OUT / "development_counts.csv", index_col="beatmap_id").query(
        "split=='val'"
    )
    scores = pd.read_csv(RUN / "sv_filter/replay.csv", index_col="beatmap_id")
    assert set(rows.beatmap_id) == set(scores.index) == set(meta.index)
    assert scores.index.is_unique and meta.index.is_unique

    def margins(series):
        return series.loc[fail].to_numpy() - series.loc[success].to_numpy()

    per_seed = []
    for seed in range(3):
        orig = margins(scores[f"H60_{seed}"])
        flat = margins(scores[f"flat_H60_{seed}"])
        archive = margins(
            pd.read_csv(
                RUN / f"rf15/{seed}/H60/val_scores.csv", index_col="beatmap_id"
            ).score
        )
        beta = fit(orig, weights)
        res = pd.DataFrame(
            dict(
                original=np.logaddexp(0, -orig * beta),
                flattened=np.logaddexp(0, -flat * beta),
                refit=np.logaddexp(0, -flat * fit(flat, weights)),
                archived=np.logaddexp(0, -archive * fit(archive, weights)),
                correct=(orig > 0).astype(float),
                flat_correct=(flat > 0).astype(float),
                p=expit(orig * beta),
                flat_p=expit(flat * beta),
            )
        )
        per_seed.append(res)
    losses = sum(per_seed) / len(per_seed)
    np.testing.assert_allclose(
        weights @ (losses.original - losses.archived), 0, atol=1e-5
    )
    delta = weights * (losses.flattened - losses.original).to_numpy()

    def subset(mask):
        mass = weights[mask].sum()
        assert mass > 0
        return dict(
            comparisons=int(mask.sum()),
            mass=mass,
            **((weights[mask] @ losses[mask]) / mass).to_dict(),
            contribution=delta[mask].sum(),
            share=delta[mask].sum() / delta.sum(),
        )

    def union(ids):
        return (fail.isin(ids) | success.isin(ids)).to_numpy()

    report = {"all": subset(np.ones(len(weights), dtype=bool))}
    full = EvalSet(rows.assign(split="val"), "val")
    for key, dataset in [("target", target_set(full)), ("all_acc", full)]:
        metrics = []
        for seed in range(3):
            orig_eval = dataset.evaluate(scores[f"H60_{seed}"].to_dict())
            flat_scores = scores[f"flat_H60_{seed}"].to_dict()
            flat_eval = dataset.evaluate(flat_scores, beta=orig_eval["beta"])
            metrics.append(
                dict(
                    original=orig_eval["nll"],
                    flattened=flat_eval["nll"],
                    refit=dataset.evaluate(flat_scores)["nll"],
                )
            )
        summary = pd.DataFrame(metrics).mean().to_dict()
        if key == "target":
            assert dataset.coverage["pairs"] == len(pairs)
            for field, value in summary.items():
                np.testing.assert_allclose(report["all"][field], value, atol=1e-7)
        else:
            report[key] = dict(comparisons=dataset.coverage["pairs"], **summary)
    for key, indicator in {
        "previous_exposure_group": meta.exposure_1s >= 0.35,
        "any_cs": meta.cs_users >= 1,
        "two_or_more_cs": meta.cs_users >= 2,
        "five_or_more_cs": meta.cs_users >= 5,
    }.items():
        mask = union(meta.index[indicator])
        report[key] = {"included": subset(mask), "remaining": subset(~mask)}
    # Only used to rank charts. Count a comparison once for the union.
    attribution = (
        pd.Series(np.r_[delta, delta], index=np.r_[fail, success])
        .groupby(level=0)
        .sum()
    )
    top = attribution.nlargest(3).index
    report["top_three_union"] = subset(union(top))
    report["examples"] = {}
    for bid in top:
        selected = union([bid])
        fail_here = (fail == bid).to_numpy()

        def average(v):
            return np.average(v[selected], weights=weights[selected])

        report["examples"][str(bid)] = dict(
            **subset(selected),
            harder=average(fail_here),
            predicted_harder=average(np.where(fail_here, losses.p, 1 - losses.p)),
            flat_predicted_harder=average(
                np.where(fail_here, losses.flat_p, 1 - losses.flat_p)
            ),
        )
    (OUT / "validation_loss.json").write_text(json.dumps(report, indent=2) + "\n")
    for key, item in report.items():
        if "included" in item:
            print(
                key,
                "share",
                item["included"]["share"],
                "weight",
                item["included"]["mass"],
            )
        else:
            print(key, item)


if __name__ == "__main__":
    main()
