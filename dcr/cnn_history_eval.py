"""Fixed-180 evaluation for the CNN history experiment.

For P4 run `python -m dcr.cnn_history_eval`. Use --legacy for the
original CNN experiment, whose validation players overlapped training.
Only endpoint scores in RUN/{0,1,2}/joint/{A,B,C,D,E}/{val,test}_scores.csv
are used. The files contain beatmap_id, score, n_frames (100 Hz).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dcr import cnn_history_data as data
from scripts.master_table_fixed180 import fit_beta, pairs, player_spearman, weights

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
ARMS = "ABCDE"
CONTRASTS = ("BA", "CA", "DA", "EA", "CB", "DC", "ED")
LEGACY_RUN_DIR = ROOT / "runs/cnn_history"


def add_run_arguments(parser):
    parser.add_argument("--legacy", action="store_true",
                        help="Read the archived H4c split and schedules instead of CNN P4.")
    parser.add_argument("--run-dir", type=Path,
                        help="Override the results directory for the selected protocol.")


def result_directory(args):
    return args.run_dir or (LEGACY_RUN_DIR if args.legacy else data.RUN_DIR)


class EvalSet:
    """Build comparisons once per split. Only validation may fit a scale."""

    def __init__(self, records: pd.DataFrame, split: str):
        if split not in ("val", "test"):
            raise ValueError(f"Expected val or test, got {split!r}")
        self.split = split
        self.rows = rows = records.loc[records.split == split]
        if rows.duplicated(["player_id", "beatmap_id"]).any():
            raise ValueError(f"{split}: duplicate player-segment/chart record")
        if not np.isfinite(rows.loss).all() or rows.player_id_base.isna().any():
            raise ValueError(f"{split}: missing outcome or base account")
        grouped = rows.groupby("player_id", sort=False)
        if not (grouped.size() >= 2).any() or not grouped.player_id_base.nunique().eq(1).all():
            raise ValueError(f"{split}: no comparisons or ambiguous base accounts")
        self.ids = sorted(map(int, rows.beatmap_id.unique()))
        self.pos = {bid: i for i, bid in enumerate(self.ids)}
        table = pairs(rows, self.pos)
        self.ia, self.ib, self.y = table["ia"], table["ib"], table["y"]
        self.weight = weights("record", table["pn"], table["n_players"])
        base = grouped.player_id_base.first().to_numpy()[table["player"]]
        accounts, self.account = np.unique(base, return_inverse=True)
        self.coverage = {
            "charts": len(self.ids), "records": len(rows), "pairs": len(self.y),
            "comparable_segments": int((grouped.size() >= 2).sum()),
            "comparable_accounts": len(accounts),
        }

    def vector(self, scores: dict[int, float]) -> np.ndarray:
        if scores.keys() != self.pos.keys():
            missing = sorted(self.pos.keys() - scores.keys())
            extra = sorted(scores.keys() - self.pos.keys())
            raise ValueError(f"{self.split}: score coverage mismatch, missing {missing[:5]}, extra {extra[:5]}")
        d = np.asarray([scores[i] for i in self.ids], dtype=np.float64)
        if d.shape != (len(self.ids),) or not np.isfinite(d).all():
            raise ValueError(f"{self.split}: expected one finite scalar per chart")
        return d

    def losses(self, d: np.ndarray, beta: float) -> np.ndarray:
        z = beta * (d[self.ib] - d[self.ia])
        return np.logaddexp(0, z) - self.y * z

    def evaluate(self, scores: dict[int, float], beta=None, *, full=False, pair_beta=None):
        """Fast record metrics. Full output also uses a separate pair-weighted scale."""
        d = self.vector(scores)
        if beta is None:
            if self.split != "val":
                raise ValueError("Test scoring requires beta fitted on validation")
            beta = fit_beta(d, self.ia, self.ib, self.y, self.weight)
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("Invalid record scale")
        pred = (np.sign(d[self.ib] - d[self.ia]) + 1) / 2
        out = {
            "beta": float(beta),
            "nll": float(np.average(self.losses(d, beta), weights=self.weight)),
            "acc_record": float(np.average(pred == self.y, weights=self.weight)),
        }
        if full:
            if pair_beta is None:
                if self.split != "val":
                    raise ValueError("Full test scoring requires pair_beta fitted on validation")
                pair_beta = fit_beta(d, self.ia, self.ib, self.y, np.ones_like(self.y))
            if not np.isfinite(pair_beta) or pair_beta <= 0:
                raise ValueError("Invalid pair scale")
            rho, _ = player_spearman(d, self.rows, self.pos)
            out.update(
                pair_beta=float(pair_beta), pair_nll=float(self.losses(d, pair_beta).mean()),
                spearman_lw=float(rho) if np.isfinite(rho) else None,
            )
        return out


def paired_contrast(test: EvalSet, deltas: np.ndarray, short: np.ndarray) -> dict:
    """Average matched seed deltas per pair, then sample whole accounts."""
    by_seed = np.average(deltas, weights=test.weight, axis=1)
    delta = deltas.mean(axis=0)
    sizes = np.bincount(test.account, weights=test.weight)
    totals = np.bincount(test.account, weights=test.weight * delta)
    rng = np.random.default_rng(20261201)
    samples = np.empty(2000)
    for i in range(len(samples)):
        draw = rng.integers(len(sizes), size=len(sizes))
        samples[i] = totals[draw].sum() / sizes[draw].sum()
    lo, hi = np.quantile(samples, [0.025, 0.975])
    result = {
        "by_seed": by_seed.tolist(), "mean": float(by_seed.mean()),
        "ci_95": [float(lo), float(hi)],
    }
    for name, mask in (("both_le_120s", short), ("any_gt_120s", ~short)):
        result[name] = {
            "pairs": int(mask.sum()), "weight": float(test.weight[mask].sum()),
            "mean": float(np.average(delta[mask], weights=test.weight[mask])) if mask.any() else None,
        }
    return result


def _read_scores(path: Path, dataset: EvalSet) -> tuple[dict, np.ndarray]:
    rows = pd.read_csv(path, usecols=["beatmap_id", "score", "n_frames"])
    indexed = rows.set_index("beatmap_id", verify_integrity=True)
    scores = indexed.score.to_dict()
    dataset.vector(scores)
    lengths = indexed.loc[dataset.ids, "n_frames"].to_numpy()
    if not np.isfinite(lengths).all() or (lengths <= 0).any() or (lengths % 1 != 0).any():
        raise ValueError(f"{path}: invalid n_frames")
    return scores, lengths


def summarize(run_dir: Path, val: EvalSet, test: EvalSet) -> dict:
    """Complete endpoint results only. Select a single primary contrast on validation."""
    files = {(seed, arm, split): run_dir / str(seed) / "joint" / arm / f"{split}_scores.csv"
             for seed in SEEDS for arm in ARMS for split in ("val", "test")}
    missing = [path for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} endpoint files, first is {missing[0]}")
    results = {arm: [] for arm in ARMS}
    losses = {arm: [] for arm in ARMS}
    lengths = {}
    for dataset in (val, test):
        split = dataset.split
        for arm in ARMS:
            for seed in SEEDS:
                path = files[seed, arm, split]
                scores, frames = _read_scores(path, dataset)
                if not np.array_equal(frames, lengths.setdefault(split, frames)):
                    raise ValueError(f"{path}: chart lengths differ across runs")
                if split == "val":
                    metrics = val.evaluate(scores, full=True)
                    results[arm].append({"seed": seed, "val": metrics})
                else:
                    v = results[arm][seed]["val"]
                    metrics = test.evaluate(scores, v["beta"], full=True, pair_beta=v["pair_beta"])
                    results[arm][seed]["test"] = metrics
                    losses[arm].append(test.losses(test.vector(scores), v["beta"]))
        if split == "val":
            val_means = {a: float(np.mean([x["val"]["nll"] for x in results[a]])) for a in ARMS}
            primary = min(ARMS[1:], key=val_means.get) + "A"

    short_chart = lengths["test"] <= 12000
    short = short_chart[test.ia] & short_chart[test.ib]
    contrasts = {}
    for a, b in CONTRASTS:
        delta = np.subtract(losses[a], losses[b])
        contrasts[f"{a}-{b}"] = paired_contrast(test, delta, short)
    primary_name = "-".join(primary)
    comparison = contrasts[primary_name]
    lo, hi = comparison["ci_95"]
    if comparison["mean"] <= -0.002 and max(comparison["by_seed"]) < 0 and hi < 0:
        decision = "advance"
    elif lo > -0.002:
        decision = "practical_gain_excluded"
    else:
        decision = "inconclusive"
    return {
        "coverage": {"val": val.coverage, "test": test.coverage},
        "val_mean_record_nll": val_means, "primary": primary_name, "decision": decision,
        "models": results, "contrasts": contrasts,
    }


def development_rows(legacy=False, *, with_train=False):
    """Use the relevant Parquet split without loading test outcomes for selection."""
    split = data.LEGACY_SPLIT if legacy else data.SPLIT
    parts = ["train", "val"] if with_train else ["val"]
    rows = pd.read_parquet(split, filters=[("split", "in", parts)],
                           columns=["split", "player_id", "player_id_base", "beatmap_id", "loss"])
    ids = pd.read_csv(data.MANIFEST, usecols=["beatmap_id"]).beatmap_id
    rows = rows.loc[rows.beatmap_id.isin(ids)].copy()
    rows["loss"] = rows.loss.astype(np.float64)
    return rows


def validation_set(rows, legacy=False):
    val = EvalSet(rows, "val")
    expected = (1450, 39351, 7576, 96098, 4310) if legacy else (2113, 23116, 3319, 125782, 1587)
    keys = ("charts", "records", "comparable_segments", "pairs", "comparable_accounts")
    if tuple(val.coverage[k] for k in keys) != expected:
        raise ValueError(f"Unexpected validation coverage {val.coverage}")
    return val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    args = parser.parse_args()
    run_dir = result_directory(args)
    records = data.load_records(data.LEGACY_SPLIT if args.legacy else data.SPLIT)
    val, test = validation_set(records, args.legacy), EvalSet(records, "test")
    if test.coverage != dict(charts=1357, records=102782, comparable_segments=11043,
                             pairs=838959, comparable_accounts=4309):
        raise ValueError(f"Unexpected fixed-180 test coverage {test.coverage}")
    summary = summarize(run_dir, val, test)
    output = run_dir / "summary.json"
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(output, summary["primary"], summary["decision"])


if __name__ == "__main__":
    main()
