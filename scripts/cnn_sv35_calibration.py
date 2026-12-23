"""P0. Validation-only Bradley–Terry calibration by held-out chart family or account.

Call CalibrationCV.crossfit on a vector ordered like cv.val.ids. The per-pair
slopes can also be applied, unchanged, to another model on these same records.
No validation pair is discarded, including pairs spanning two family folds.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4  # noqa: E402
from scripts import cnn_sv35_length as study  # noqa: E402

OUT = p4.RUN_DIR / "window/calibration"
SEED = 20261217
N_FOLDS = 5
SUNNY = "5cc0f57a0cc628b7b33a04c9de04cd730602e6309307d9f59c9329ef11f40653"
METHODS = ("family", "account")
GROUPS = ("all", *study.CELLS, "any_short", "both_long", "zero", "exposed")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_folds(ids, seed, n=N_FOLDS):
    """Shuffle sorted unique cluster IDs once, then distribute round-robin."""
    unique, inverse = np.unique(ids, return_inverse=True)
    if not 3 <= n <= len(unique):
        raise ValueError("Not enough distinct groups for the requested folds")
    order = np.random.default_rng(seed).permutation(len(unique))
    return (order % n)[inverse]


def make_folds(ds, family, by, seed=SEED):
    """Emit fold name, calibration indices, evaluation indices in pair space."""
    if ds.split != "val":
        raise ValueError("Use validation comparisons only")
    if by == "family":
        folds = assign_folds(family, seed)
        a, b = folds[ds.ia], folds[ds.ib]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        for i, j in combinations_with_replacement(range(N_FOLDS), 2):
            train = (lo != i) & (lo != j) & (hi != i) & (hi != j)
            evaluate = (lo == i) & (hi == j)
            yield f"f{i}-{j}", np.flatnonzero(train), np.flatnonzero(evaluate)
    elif by == "account":
        folds = assign_folds(ds.account, seed)
        for i in range(N_FOLDS):
            yield f"a{i}", np.flatnonzero(folds != i), np.flatnonzero(folds == i)
    else:
        raise ValueError("Expected family or account")


def fit_slope(dz, y, w):
    """Solve the convex score equation with the repository's beta bounds."""
    if not len(dz) or np.any(w <= 0):
        raise ValueError("Each fit requires positive mass")
    if not np.any(dz):
        return 1.0
    base = w * dz

    def derivative(beta):
        return np.sum(base * (expit(dz * beta) - y))

    lo, hi = 1e-6, 1e3
    if derivative(lo) >= 0:
        return lo
    if derivative(hi) <= 0:
        return hi
    return float(brentq(derivative, lo, hi, xtol=1e-11))


class CalibrationCV:
    """Compute a common split schedule and share it across models and seeds."""

    def __init__(self, seed=SEED):
        # Read the single validation partition. Use the label-free raster index
        # for durations without opening any parent split file or raw outcomes.
        self.val = p4.evaluation("val")
        ds = self.val
        meta = p4.chart_table().query("split == 'val'").loc[ds.ids]
        index = p4.history.CACHE_DIR / "index.json"
        self.index_sha = _sha(index)
        if (
            self.index_sha
            != json.loads((study.ROOT / "stats.json").read_text())["cache_sha256"]
        ):
            raise ValueError("Mismatched frame count index")
        cache = {
            i: (n, notes)
            for sh in json.loads(index.read_text())["shards"]
            for i, n, notes, *_ in sh["entries"]
            if i in ds.pos
        }
        self.frames = np.array([cache[i][0] for i in ds.ids])
        np.testing.assert_array_equal([cache[i][1] for i in ds.ids], meta.notes)
        self.family = meta.beatmapset_id.to_numpy()
        self.masks = study.duration_masks(ds, self.frames)
        zero = meta.exposed.to_numpy() == 0
        unexposed = zero[ds.ia] & zero[ds.ib]
        self.masks.update(zero=unexposed, exposed=~unexposed)
        self.fold_seed = seed
        self.folds = {k: list(make_folds(ds, self.family, k, seed)) for k in METHODS}
        for groups in self.folds.values():
            indices = np.concatenate([ev for _, _, ev in groups])
            np.testing.assert_array_equal(np.sort(indices), np.arange(len(ds.y)))

    def read_scores(self, path, *, column="score"):
        """Read a complete val CSV, including charts without a comparable record."""
        raw = pd.read_csv(path, float_precision="round_trip").set_index(
            "beatmap_id", verify_integrity=True
        )
        if "split" in raw and not raw.split.eq("val").all():
            raise ValueError("Use validation scores only")
        values = self.val.vector(raw[column].to_dict())
        if column == "score" or "n_frames" in raw:
            np.testing.assert_array_equal(
                raw.loc[self.val.ids, "n_frames"], self.frames
            )
        return values

    def losses(self, raw, beta):
        """Use a fixed scalar or a vector of per-pair, held-out slopes."""
        raw, beta = np.asarray(raw, dtype=float), np.asarray(beta, dtype=float)
        if raw.shape != (len(self.val.ids),) or not np.isfinite(raw).all():
            raise ValueError("Invalid validation score vector")
        if (
            beta.shape not in ((), self.val.y.shape)
            or not np.isfinite(beta).all()
            or (beta <= 0).any()
        ):
            raise ValueError("Invalid or misaligned slopes")
        return self.val.losses(raw, beta)

    def crossfit(self, raw, by="family", *, include_length=True):
        """Fit one pooled slope and optionally six duration slopes on identical folds."""
        raw = np.asarray(raw, dtype=float)
        ds = self.val
        if raw.shape != (len(ds.ids),) or not np.isfinite(raw).all():
            raise ValueError("Expected one finite score per validation chart")
        diff = raw[ds.ib] - raw[ds.ia]
        slopes = {"global": np.full(len(diff), np.nan)}
        if include_length:
            slopes["length"] = np.full(len(diff), np.nan)
        fits = []
        for key, fit, ev in self.folds[by]:
            for group in ("all", *study.CELLS) if include_length else ("all",):
                target = "global" if group == "all" else "length"
                m = self.masks[group]
                subset, use = fit[m[fit]], ev[m[ev]]
                if not len(use):
                    continue
                beta = fit_slope(diff[subset], ds.y[subset], ds.weight[subset])
                if np.isfinite(slopes[target][use]).any():
                    raise ValueError("Duplicate evaluation pair")
                slopes[target][use] = beta
                fits.append(
                    dict(
                        fold=key,
                        group=group,
                        fit_pairs=len(subset),
                        pairs=len(use),
                        mass=ds.weight[use].sum(),
                        beta=beta,
                    )
                )
        result = dict(fits=fits, correct=(np.sign(diff) + 1) / 2 == ds.y)
        for target, beta in slopes.items():
            result[target + "_beta"] = beta
            result[target + "_loss"] = self.losses(raw, beta)
        return result


def archived_inputs(cv):
    models, hashes = {}, {}
    for name in ("H60", "M", "XL"):
        models[name] = []
        for seed in study.SEEDS:
            path = study.ROOT / str(seed) / name / "val_scores.csv"
            info = json.loads(path.with_name("result.json").read_text())
            digest = _sha(path)
            if (
                digest != info["val_scores_sha256"]
                or info["protocol"] != p4.PROTOCOL
                or info["schedule_sha256"]
                != p4.manifest()["plans"][str(seed)]["sha256"]
                or info["cache_sha256"] != cv.index_sha
                or info["seed"] != seed
                or info["arm"] != name
                or info["sv"]
                or info["od_input"] != "head"
                or info["stage"] != "joint"
            ):
                raise ValueError(f"Unmatched SV35 score file {path}")
            raw = cv.read_scores(path)
            np.testing.assert_allclose(
                cv.val.evaluate(dict(zip(cv.val.ids, raw, strict=True)))["nll"],
                info["validation"]["nll"],
                rtol=0,
                atol=1e-10,
            )
            hashes[str(path.relative_to(study.ROOT))] = digest
            models[name].append(raw)
    path = study.ROOT / "reference/val_sunny.csv"
    if _sha(path) != SUNNY:
        raise ValueError("Unexpected Sunny validation predictions")
    hashes[str(path.relative_to(study.ROOT))] = SUNNY
    models["Sunny"] = [cv.read_scores(path, column="Sunny")]
    return models, hashes


def evaluate(cv, models, *, details=True):
    ds = cv.val
    records, fits = [], []
    for by in METHODS:
        for arm, vectors in models.items():
            results = []
            for seed, raw in enumerate(vectors):
                r = cv.crossfit(raw, by)
                results.append(r)
                if details:
                    fits.extend(
                        dict(by=by, arm=arm, seed=seed if arm != "Sunny" else None, **x)
                        for x in r["fits"]
                    )
            pooled = np.array([r["global_loss"] for r in results])
            grouped = np.array([r["length_loss"] for r in results])
            correct = np.mean([r["correct"] for r in results], axis=0)
            for group in GROUPS if details else ("all",):
                m = cv.masks[group]
                w = ds.weight[m]
                base = np.average(pooled[:, m], weights=w, axis=1)
                calibrated = np.average(grouped[:, m], weights=w, axis=1)
                score = dict(
                    split_seed=cv.fold_seed,
                    by=by,
                    arm=arm,
                    group=group,
                    pairs=int(m.sum()),
                    weight=w.sum(),
                    global_nll=base.mean(),
                    length_nll=calibrated.mean(),
                    delta=(calibrated - base).mean(),
                    accuracy=np.average(correct[m], weights=w),
                )
                if details:
                    vals = dict(
                        global_loss=pooled[:, m].mean(0),
                        length_loss=grouped[:, m].mean(0),
                    )
                    pairs = [("length_loss", "global_loss")]
                    key = "length_loss-global_loss"
                    low, high = study.account_intervals(
                        ds.account[m], w, vals, pairs, study.DRAWS
                    )[key]
                    loo = study.leave_family(
                        cv.family[ds.ia[m]], cv.family[ds.ib[m]], w, vals, pairs
                    )[key]
                    score.update(
                        low=low, high=high, loo_min=loo["min"], loo_max=loo["max"]
                    )
                    if arm != "Sunny":
                        score.update(
                            {f"seed_{i}": d for i, d in enumerate(calibrated - base)}
                        )
                records.append(score)
    return pd.DataFrame(records), pd.DataFrame(fits)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv = CalibrationCV()
    models, hashes = archived_inputs(cv)
    rows, fits = evaluate(cv, models)
    rows.to_csv(OUT / "groups.csv", index=False)
    fits.to_csv(OUT / "folds.csv", index=False)
    overall = rows.query("group == 'all'")
    print(overall.round(6).to_string(index=False), flush=True)
    # Vary only the fold assignment. All models see identical folds per repeat.
    repeat = [overall]
    for seed in range(SEED + 1, SEED + 5):
        rep = CalibrationCV(seed)
        if rep.val.ids != cv.val.ids:
            raise ValueError("Different chart order across repetitions")
        repeat.append(evaluate(rep, models, details=False)[0])
    repeated = pd.concat(repeat, ignore_index=True)
    repeated[repeat[-1].columns].to_csv(OUT / "partitions.csv", index=False)
    print(repeated.groupby(["by", "arm"]).delta.agg(["min", "mean", "max"]).round(6))
    meta = dict(
        protocol=p4.PROTOCOL,
        split="val",
        rows_sha256=p4.manifest()["coverage"]["val"]["rows_sha256"],
        coverage=cv.val.coverage,
        weight=float(cv.val.weight.sum()),
        hashes=hashes,
        fold_seed=SEED,
        folds=N_FOLDS,
        repetitions=5,
        script_sha256=_sha(Path(__file__)),
        bootstrap=study.DRAWS,
        bootstrap_unit="base account, fixed out-of-fold slopes",
    )
    (OUT / "summary.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
