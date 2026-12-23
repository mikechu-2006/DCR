"""Record-weighted SV35 test NLL by the two charts' durations.

Run from the repository root. --arms with no names evaluates the fixed references.
Any partial run, including --quick, goes in a separate analysis subdirectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4  # noqa: E402

ROOT = p4.RUN_DIR / "length"
ARMS = ("M", "L", "XL", "H60", "R60")
SEEDS = (0, 1, 2)
REFERENCES = ("DCR", "Sunny")
CELLS = ("SS", "SM", "SL", "MM", "ML", "LL")
DRAWS = 2000
RNG_SEED = 20261216  # Match the original paired-account analysis.


def duration_masks(ds, frames):
    """Unordered duration pairs on the full 100 Hz chart raster."""
    x = np.asarray(frames)
    if x.shape != (len(ds.ids),) or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Expected one positive frame count per chart")
    a, b = x[ds.ia], x[ds.ib]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    small = np.searchsorted((12000, 24000), lo)
    large = np.searchsorted((12000, 24000), hi)
    masks = {"all": np.ones(len(a), bool)}
    for cell in CELLS:
        i, j = map("SML".index, cell)
        masks[cell] = (small == i) & (large == j)
    masks.update(
        any_short=small == 0,
        cross120=(small == 0) & (large > 0),
        both_long=small > 0,
        x2=hi >= 2 * lo,
        close=4 * hi <= 5 * lo,
    )
    return masks


def contrasts(arms):
    # For CNN vs CNN, put the later arm on the left, e.g. H60-L and R60-H60.
    return [(a, b) for i, a in enumerate(arms) for b in (*arms[:i], *REFERENCES)] + [
        ("Sunny", "DCR")
    ]


def check_endpoint(arm, seed, train, test):
    """Reject stale split, ablation, schedule or mismatched test export."""
    plan = p4.manifest()["plans"][str(seed)]
    expected = dict(
        seed=seed,
        arm=arm,
        stage="joint",
        protocol=p4.PROTOCOL,
        protocol_sha256=hashlib.sha256(p4.SPLIT_INFO.read_bytes()).hexdigest(),
        schedule_sha256=plan["sha256"],
        steps=plan["end"][0],
        views=plan["end"][1],
        sv=False,
        od_input="head",
        power=2,
        scale=0.4,
        primary="full",
        active_cnn_channels=12,
        active_raw_channels=18 if arm == "R60" else 0,
    )
    for k, v in expected.items():
        if train.get(k) != v:
            raise ValueError(f"Unexpected {k} for {arm}_{seed}")
    for k in ("arm", "seed", "checkpoint_sha256"):
        if train[k] != test[k]:
            raise ValueError(f"Mismatched test export {k} for {arm}_{seed}")


def load_scores(root, arms, seeds, val, test, frames):
    """Enforce complete ID and raster alignment across all requested endpoints."""
    hashes = {}

    def checked(path):
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    ref = root / "reference"
    reference = json.loads(checked(ref / "summary.json").read_text())
    table = pd.read_csv(checked(ref / "scores.csv"), float_precision="round_trip")
    if (
        reference["protocol"] != p4.PROTOCOL
        or hashes["reference/scores.csv"] != reference["audit"]["outputs"]["scores.csv"]
    ):
        raise ValueError("Reference scores disagree with the SV35 audit")
    table = table.loc[table.split == "test"].set_index("beatmap_id", verify_integrity=True)
    data = {"val": {}, "test": {k: table[k].to_dict() for k in REFERENCES}, "endpoints": {}}
    for k in REFERENCES:
        test.vector(data["test"][k])
    for arm in arms:
        for seed in seeds:
            folder = root / str(seed) / arm
            train = json.loads(checked(folder / "result.json").read_text())
            meta = json.loads(checked(folder / "test_meta.json").read_text())
            check_endpoint(arm, seed, train, meta)
            # A scores-only archive can be rescored. If the endpoint is present,
            # also verify that it is the one used for both prediction files.
            checkpoint = folder / "final.pt"
            if checkpoint.exists():
                checked(checkpoint)
                if hashes[str(checkpoint.relative_to(root))] != train["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint hash mismatch for {checkpoint}")
            data["endpoints"][f"{arm}_{seed}"] = train
            for ds, record in ((val, train), (test, meta)):
                path = folder / f"{ds.split}_scores.csv"
                df = pd.read_csv(checked(path), float_precision="round_trip").set_index(
                    "beatmap_id", verify_integrity=True
                )
                if hashes[str(path.relative_to(root))] != record[f"{ds.split}_scores_sha256"]:
                    raise ValueError(f"Score hash mismatch for {path}")
                scores = df.score.to_dict()
                ds.vector(scores)
                if not np.array_equal(df.loc[ds.ids, "n_frames"], [frames[i] for i in ds.ids]):
                    raise ValueError(f"{path} does not match the 100 Hz chart cache")
                data[ds.split][f"{arm}_{seed}"] = scores
    return data, reference, hashes


def calibrated_losses(val, test, data, scales, arms, seeds):
    """Per-seed validation scales, no test or group-specific fitting."""
    if val.split != "val" or test.split != "test":
        raise ValueError("Expected separate validation and test sets")
    calibration = {k: {"beta": float(scales[k])} for k in REFERENCES}
    for name, values in data["val"].items():
        if name in REFERENCES:
            raise ValueError("Use the independently calibrated reference scales")
        calibration[name] = val.evaluate(values)
    losses = {}
    for k, info in calibration.items():
        beta = info["beta"]
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError(f"Invalid validation beta for {k}")
        losses[k] = test.losses(test.vector(data["test"][k]), beta)
    for arm in arms:
        # Averaging scores or probabilities here would turn the experiment into
        # an ensemble comparison and would erase part of the seed variability.
        losses[arm] = sum(losses[f"{arm}_{i}"] for i in seeds) / len(seeds)
    return losses, calibration


def account_intervals(accounts, weight, values, pairs, draws):
    """Paired percentile bootstrap of the ratio of total loss to total mass."""

    def totals(v):
        return np.bincount(accounts, weights=v)

    mass = totals(weight)
    names = list(values)
    stats = np.column_stack([mass] + [totals(weight * values[k]) for k in names])
    stats = stats[mass > 0]
    rng = np.random.default_rng(RNG_SEED)
    n = len(stats)
    samples = np.empty((draws, len(names)))
    for start in range(0, draws, 100):
        size = min(100, draws - start)
        ids = rng.integers(n, size=(size, n)) + np.arange(size)[:, None] * n
        counts = np.bincount(ids.ravel(), minlength=size * n).reshape(size, n)
        summed = np.einsum("ij,jk->ik", counts, stats)
        samples[start : start + size] = summed[:, 1:] / summed[:, :1]
    return {
        f"{a}-{b}": np.quantile(
            samples[:, names.index(a)] - samples[:, names.index(b)], (0.025, 0.975)
        ).tolist()
        for a, b in pairs
    }


def leave_family(left, right, weight, values, pairs):
    """Remove every pair touching one family, keeping all other weights fixed."""
    families, codes = np.unique(np.concatenate((left, right)), return_inverse=True)
    a, b = np.split(codes, 2)

    def kept(v):
        return (
            v.sum()
            - np.bincount(a, weights=v, minlength=len(families))
            - np.bincount(b, weights=v * (a != b), minlength=len(families))
        )

    mass = kept(weight)
    if (mass <= weight.sum() * 1e-12).any():
        return {}
    means = {k: kept(weight * x) / mass for k, x in values.items()}
    out = {}
    for i, j in pairs:
        d = means[i] - means[j]
        out[f"{i}-{j}"] = dict(
            min=float(d.min()),
            max=float(d.max()),
            min_without=int(families[d.argmin()]),
            max_without=int(families[d.argmax()]),
        )
    return out


def summarize(ds, frames, family, losses, arms, seeds, draws):
    pairs = contrasts(arms)
    out = {}
    for group, m in duration_masks(ds, frames).items():
        if not m.any():
            continue
        w, account = ds.weight[m], ds.account[m]
        share = float(w.sum() / ds.weight.sum())
        nll = {k: float(np.average(loss[m], weights=w)) for k, loss in losses.items()}
        delta = {f"{a}-{b}": nll[a] - nll[b] for a, b in pairs}
        by_seed = {}
        for a, b in pairs:
            if a in arms:
                by_seed[f"{a}-{b}"] = [
                    nll[f"{a}_{i}"] - (nll[f"{b}_{i}"] if b in arms else nll[b]) for i in seeds
                ]
        values = {k: losses[k][m] for k in (*arms, *REFERENCES)}
        out[group] = dict(
            pairs=int(m.sum()),
            weight=float(w.sum()),
            share=share,
            accounts=len(np.unique(account)),
            nll=nll,
            delta=delta,
            contribution={k: share * d for k, d in delta.items()},
            seed_gaps=by_seed,
            ci95=account_intervals(account, w, values, pairs, draws) if draws else {},
            loo=leave_family(family[ds.ia[m]], family[ds.ib[m]], w, values, pairs),
        )
    for partition in (CELLS, ("SS", "cross120", "both_long"), ("any_short", "both_long")):
        cells = [out[k] for k in partition if k in out]
        if sum(r["pairs"] for r in cells) != len(ds.y):
            raise ValueError(f"Not a partition: {partition}")
        for k in losses:
            value = sum(row["share"] * row["nll"][k] for row in cells)
            np.testing.assert_allclose(value, out["all"]["nll"][k], atol=1e-12, rtol=0)
    return out


def analyze(root, arms=ARMS, seeds=SEEDS, quick=False):
    frames = p4.ChartCache().frames
    charts = p4.chart_table()
    draws = 0 if quick else DRAWS
    result = dict(
        protocol=p4.PROTOCOL,
        manifest_sha256=hashlib.sha256(p4.SPLIT_INFO.read_bytes()).hexdigest(),
        arms=arms,
        seeds=seeds,
        references=REFERENCES,
        primary="full",
        groups="100 Hz, S <= 120 s < M <= 240 s < L. both_long means both > 120 s.",
        weight="2/(n-1) within each retained player period, fixed across groups and dan",
        estimate="mean of independently calibrated seed NLLs. Delta = left minus right.",
        calibration="CNN and Sunny use SV35 P4 val. DCR uses its own SV35-filtered validation.",
        bootstrap=dict(
            unit="base account",
            draws=draws,
            seed=RNG_SEED,
            interval="pointwise paired percentile 95%, fixed charts, seeds and scales",
        ),
        loo="drop pairs touching either side of one beatmapset, keep other weights fixed",
    )
    for mode in ("full", "dan"):
        val, test = (p4.evaluation(part, dan=mode == "dan") for part in ("val", "test"))
        if mode == "full":
            data, reference, result["inputs_sha256"] = load_scores(
                root, arms, seeds, val, test, frames
            )
        losses, calibration = calibrated_losses(
            val, test, data, reference[mode]["scales"], arms, seeds
        )
        for name, endpoint in data["endpoints"].items():
            expected = endpoint["validation" if mode == "full" else "dan"]["nll"]
            np.testing.assert_allclose(calibration[name]["nll"], expected, atol=1e-10, rtol=0)
        report = summarize(
            test,
            [frames[i] for i in test.ids],
            charts.loc[test.ids, "beatmapset_id"].to_numpy(),
            losses,
            arms,
            seeds,
            draws,
        )
        for cell in ("all", *CELLS):
            check = reference[mode]["comparison"][cell]["current"]
            if report[cell]["pairs"] != check["pairs"]:
                raise ValueError(f"Reference pair count mismatch in {mode}/{cell}")
            for model in REFERENCES:
                np.testing.assert_allclose(
                    report[cell]["nll"][model], check["nll"][model], atol=1e-12, rtol=0
                )
        result[mode] = dict(
            groups=report,
            val=val.coverage,
            test=test.coverage,
            scales={k: x["beta"] for k, x in calibration.items()},
            val_nll={
                k: x["nll"] for k, x in {**calibration, **reference[mode]["validation"]}.items()
            },
            reference_val_pairs=reference[mode]["validation_pairs"],
        )
        del losses
    return result


def save_report(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    groups, gaps, seeds = [], [], []
    arms = result["arms"]
    models = (*arms, *REFERENCES)
    for mode in ("full", "dan"):
        for group, row in result[mode]["groups"].items():
            meta = dict(
                mode=mode,
                group=group,
                pairs=row["pairs"],
                accounts=row["accounts"],
                weight=row["weight"],
                share=row["share"],
            )
            groups.append({**meta, **{k: row["nll"][k] for k in models}})
            for name, delta in row["delta"].items():
                lo, hi = row["ci95"].get(name, (None, None))
                by_seed = {
                    f"seed_{s}": gap
                    for s, gap in zip(result["seeds"], row["seed_gaps"].get(name, []))
                }
                gaps.append(
                    dict(
                        mode=mode,
                        group=group,
                        contrast=name,
                        delta=delta,
                        ci_low=lo,
                        ci_high=hi,
                        contribution=row["contribution"][name],
                        **by_seed,
                        **row["loo"].get(name, {}),
                    )
                )
            for arm in arms:
                for seed in result["seeds"]:
                    name = f"{arm}_{seed}"
                    seeds.append(
                        dict(
                            mode=mode,
                            group=group,
                            arm=arm,
                            seed=seed,
                            beta=result[mode]["scales"][name],
                            val_nll=result[mode]["val_nll"][name],
                            nll=row["nll"][name],
                        )
                    )
    table = pd.DataFrame(groups)
    table.to_csv(directory / "groups.csv", index=False)
    pd.DataFrame(gaps).to_csv(directory / "contrasts.csv", index=False)
    if seeds:
        pd.DataFrame(seeds).to_csv(directory / "seeds.csv", index=False)
    (directory / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        table.loc[
            table.group.isin(("all", *CELLS)), ["mode", "group", "pairs", "share", *models]
        ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
    )
    print(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms",
        choices=ARMS,
        nargs="*",
        default=ARMS,
        help="Select CNNs. Leave empty to evaluate DCR and Sunny alone.",
    )
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--quick", action="store_true", help="Skip account bootstrap")
    args = parser.parse_args()
    arms = tuple(k for k in ARMS if k in args.arms)
    seeds = tuple(s for s in SEEDS if s in args.seeds)
    directory = ROOT / "analysis"
    if arms != ARMS or seeds != SEEDS or args.quick:
        tag = "_".join(arms) + "_s" + "".join(map(str, seeds)) if arms else "references"
        directory /= tag + ("_quick" if args.quick else "")
    save_report(analyze(ROOT, arms, seeds, args.quick), directory)


if __name__ == "__main__":
    main()
