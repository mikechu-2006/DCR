"""Orthogonal H60 seed contrasts on P4/SV35 validation comparisons.

After the 16 cells and four controls have finished, run
  OPENBLAS_NUM_THREADS=1 python -B scripts/cnn_sv35_seed_anova.py
  python -B -m unittest scripts.test_cnn_sv35_seed_anova

Use summary.json for main and total effects and the repeat/order controls,
components.csv for the 15 disjoint terms, contrasts.csv for individual flips,
runs.csv for score scales and losses, and sensitivity.csv for conditional
account intervals and leave-one-family checks. All are in seeds/anova/.
Raw and shape results never fit beta. The separate oof columns use family cross-fitting.
"""

from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_calibration import CalibrationCV, _sha, p4, study  # noqa: E402

BASE = p4.RUN_DIR / "seeds"
FACTORS = ("cnn_init", "warm_plan", "attention_init", "joint_plan")
CELLS = tuple("".join(s) for s in product("01", repeat=len(FACTORS)))
CONTROLS = ("copy0", "copy1", "order0", "order1")
NAMES = CELLS + CONTROLS
TERMS = tuple(t for k in range(1, 5) for t in combinations(range(4), k))


def check_design(configs):
    """Check which inputs actually change in each cell, from training manifests."""
    plans = p4.manifest()["plans"]
    inputs = {name: {} for name in ("warm", "initial", "attention", "sha")}
    for name in NAMES:
        cfg = configs[name]
        bits = name if name in CELLS else name[-1] * 4
        joint = plans[bits[3]]
        steps, views = np.subtract(joint["end"], joint["warm"])
        if (
            cfg["task"] != name
            or cfg["levels"] != list(map(int, bits))
            or cfg["stage"] != "joint"
            or cfg["field"] != 6001
            or cfg["schedule"] != joint["sha256"]
            or cfg["config"]["protocol"] != p4.PROTOCOL
            or cfg["steps"] != steps
            or cfg["views"] != views
            or cfg["config"]["sv"]
            or cfg["config"]["od_input"] != "head"
        ):
            raise ValueError(f"Inconsistent factor metadata for {name}")
        for key, expected in (
            ("warm", bits[:2]),
            ("initial", bits[:3]),
            ("attention", bits[2]),
            ("sha", name if name.startswith("order") else bits[3]),
        ):
            if inputs[key].setdefault(expected, cfg[key]) != cfg[key]:
                raise ValueError(f"Unexpected change of {key} at {name}")
    for key, digests in inputs.items():
        if len(set(digests.values())) != len(digests):
            raise ValueError(f"Different levels of {key} share the same hash")


def inputs(cv, root):
    """Verify complete SV35 validation predictions before entering any contrast."""
    if cv.val.split != "val":
        raise ValueError("Expected validation records only")
    values, files, configs = {}, {}, {}
    for name in NAMES:
        path = root / name / "val_scores.csv"
        meta = path.with_name("result.json")
        info = json.loads(meta.read_text())
        configs[name] = info["config"]
        digest = _sha(path)
        if info["files"]["val_scores.csv"] != digest:
            raise ValueError(f"Wrong score digest for {name}")
        values[name] = cv.read_scores(path)
        if "unscaled" in info:
            loss = np.average(cv.losses(values[name], 1.0), weights=cv.val.weight)
            np.testing.assert_allclose(
                loss, info["unscaled"]["nll"], rtol=0, atol=1e-10
            )
        files[name] = dict(scores=digest, result=_sha(meta))
    check_design(configs)
    return values, files


def margins(ds, values):
    """Global shifts cancel in each comparison. RMS scaling keeps its orientation."""
    if ds.split != "val" or set(values) != set(NAMES):
        raise ValueError(
            "Require the complete 16-cell design and four validation controls"
        )
    x = np.stack([values[name] for name in NAMES]).astype(float)
    if x.shape != (len(NAMES), len(ds.ids)) or not np.isfinite(x).all():
        raise ValueError("Invalid validation scores")
    raw = x[:, ds.ib] - x[:, ds.ia]
    rms = np.sqrt(np.average(raw**2, axis=1, weights=ds.weight))
    if not np.isfinite(rms).all() or np.any(rms <= 0):
        raise ValueError("Nonpositive or invalid pair RMS")
    return raw, raw / rms[:, None], rms


def orthogonal(x, weight):
    """Squared Walsh coefficients per pair for all 15 nonempty subsets."""
    if x.shape != (len(CELLS), len(weight)) or not np.isfinite(x).all():
        raise ValueError("Invalid factor matrix")
    signs = np.array([[int(s) * 2 - 1 for s in cell] for cell in CELLS])
    basis = np.stack([np.prod(signs[:, t], axis=1) for t in TERMS])
    centered = x - x.mean(axis=0)
    coeff = basis @ centered / len(CELLS)
    energy = coeff**2
    np.testing.assert_allclose(
        energy.sum(axis=0), x.var(axis=0), rtol=1e-10, atol=1e-22
    )
    return energy, np.average(energy, weights=weight, axis=1)


def paired_controls():
    """The second configuration differs at exactly the stated factor or control."""
    for i, factor in enumerate(FACTORS):
        for a in CELLS:
            if a[i] == "0":
                yield factor, a, a[:i] + "1" + a[i + 1 :]
    for bit in ("0", "1"):
        yield "copy", bit * 4, "copy" + bit
        yield "order", bit * 4, "order" + bit
    yield "diagonal", "0000", "1111"


def contrasts(ds, raw, shape, scale):
    """Equal mixture gain over the mean loss, at the fixed training scale."""

    def avg(x):
        return float(np.average(x, weights=ds.weight))

    rows = []
    for kind, a, b in paired_controls():
        i, j = NAMES.index(a), NAMES.index(b)
        x, y = raw[i], raw[j]
        mse, aligned = avg((x - y) ** 2), avg((shape[i] - shape[j]) ** 2)
        scale_mse = (scale[i] - scale[j]) ** 2
        np.testing.assert_allclose(
            mse, scale_mse + scale[i] * scale[j] * aligned, rtol=1e-10, atol=1e-16
        )
        # Label-linear terms cancel in this identity.
        gap = 0.5 * (np.logaddexp(0, x) + np.logaddexp(0, y)) - np.logaddexp(
            0, 0.5 * (x + y)
        )
        if gap.min() < -1e-12:
            raise ValueError("Negative Jensen gap")
        rows.append(
            dict(
                kind=kind,
                left=a,
                right=b,
                raw_mse=mse,
                shape_mse=aligned,
                scale_mse=scale_mse,
                disagreement=avg(np.sign(x) != np.sign(y)),
                jensen=avg(gap),
            )
        )
    return pd.DataFrame(rows)


def sensitivity(ds, family, mode, energy):
    """Reweight pair-wise energies, retaining the original per-model RMS scales."""
    den = energy.sum(axis=0)
    mass = ds.weight * den
    if mass.sum() <= 1e-24:
        return []
    values = {"zero": np.zeros_like(den)}
    for i, factor in enumerate(FACTORS):
        main = energy[TERMS.index((i,))]
        total = energy[[i in t for t in TERMS]].sum(axis=0)
        for label, num in (("main", main), ("total", total)):
            values[factor + "." + label] = np.divide(
                num, den, out=np.zeros_like(den), where=den > 0
            )
    names = [key for key in values if key != "zero"]
    pairs = [(name, "zero") for name in names]
    ci = study.account_intervals(ds.account, mass, values, pairs, study.DRAWS)
    loo = study.leave_family(family[ds.ia], family[ds.ib], mass, values, pairs)
    result = []
    for key in names:
        factor, term = key.split(".")
        lo, hi = ci[key + "-zero"]
        result.append(
            dict(
                mode=mode,
                factor=factor,
                term=term,
                share=np.average(values[key], weights=mass),
                account_lo=lo,
                account_hi=hi,
                **loo.get(key + "-zero", {}),
            )
        )
    return result


def analyze(ds, values, family=None):
    if (
        len(ds.weight) == 0
        or np.any(ds.weight <= 0)
        or not np.isfinite(ds.weight).all()
    ):
        raise ValueError("Expected positive validation weights")
    raw, shape, scale = margins(ds, values)
    flip = contrasts(ds, raw, shape, scale)
    runs = pd.DataFrame(
        dict(
            cell=NAMES,
            rms=scale,
            raw_nll=np.average(
                np.logaddexp(0, raw) - ds.y * raw, axis=1, weights=ds.weight
            ),
            accuracy=np.average(
                (np.sign(raw) + 1) / 2 == ds.y, axis=1, weights=ds.weight
            ),
        )
    )
    results = dict(
        order=FACTORS,
        split=ds.split,
        pairs=len(ds.y),
        weight=ds.weight.sum(),
        cells=CELLS,
        controls=CONTROLS,
        contrasts=flip.groupby("kind").mean(numeric_only=True).to_dict(orient="index"),
        definitions=[
            "Raw margins use beta=1. Shape divides each run by its weighted pair RMS.",
            "Components partition the uniform population variance across these 16 cells.",
            "Total shares include every interaction involving a factor. Totals overlap.",
            "Averages over 8 one-factor flips fix the other 3 levels in each contrast.",
            "Only two levels per factor. Endpoint differences include possible numerical nondeterminism.",
            "The joint plan changes sampled batches and their order, with a small change in update count.",
            "copy repeats and joint batch order permutations are measured at two opposite cells only.",
            "Account intervals and family exclusions hold all fitted models and full-val RMS scales fixed.",
        ],
    )
    for row in results["contrasts"].values():
        for mode in ("raw", "shape"):
            row[mode + "_rms"] = np.sqrt(row[mode + "_mse"])
    components, checks = [], []
    for mode, array in (("shape", shape), ("raw", raw)):
        energy, parts = orthogonal(array[: len(CELLS)], ds.weight)
        variance = float(parts.sum())

        def ratio(value):
            return float(value / variance) if variance > 1e-24 else None

        for term, value in zip(TERMS, parts, strict=True):
            components.append(
                dict(
                    mode=mode,
                    order=len(term),
                    term="*".join(FACTORS[i] for i in term),
                    variance=value,
                    share=ratio(value),
                )
            )
        factors = {}
        for i, factor in enumerate(FACTORS):
            main = parts[TERMS.index((i,))]
            total = sum(value for t, value in zip(TERMS, parts, strict=True) if i in t)
            mse = results["contrasts"][factor][mode + "_mse"]
            np.testing.assert_allclose(mse, 4 * total, rtol=1e-10, atol=1e-20)
            factors[factor] = dict(
                main=ratio(main), total=ratio(total), flip_rms=np.sqrt(mse)
            )
        results[mode] = dict(
            variance=variance, interactions=ratio(parts[4:].sum()), factors=factors
        )
        if family is not None:
            checks.extend(sensitivity(ds, family, mode, energy))
    return results, dict(
        components=pd.DataFrame(components),
        contrasts=flip,
        runs=runs,
        sensitivity=pd.DataFrame(checks),
    )


def verify_checkpoints():
    """Regenerate every treatment, verify all warm and final checkpoint tensors."""
    import torch

    from scripts import cnn_sv35_seed_factors as factors

    for seed in (0, 1):
        ctx = factors.base.prepare(seed)
        for name in factors.WARM + NAMES:
            if factors.digits(name)[-1] != seed:
                continue
            folder = factors.ROOT / name
            model, cfg, _ = factors.setup(ctx, name)
            if not factors.job.check(folder, cfg):
                raise ValueError(f"Incomplete results {name}")
            state = torch.load(
                folder / "final.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(state["model"])
            expected = factors.job.read(folder / "result.json")["state"]
            if state["config"] != cfg or factors.rf.old.state_digest(model) != expected:
                raise ValueError(f"Wrong weights {name}")


def calibrated(cv, values):
    """Separate the variance of a scalar metric from the variance of predictions."""
    ds = cv.val
    z, nll = {}, {}
    for name in NAMES:
        x = values[name]
        fitted = cv.crossfit(x, include_length=False)
        z[name] = fitted["global_beta"] * (x[ds.ib] - x[ds.ia])
        nll[name] = float(np.average(fitted["global_loss"], weights=ds.weight))
    xy = np.array([nll[name] for name in CELLS])[:, None]
    _, parts = orthogonal(xy, np.ones(1))
    rows = []
    for kind, a, b in paired_controls():
        avg = 0.5 * (z[a] + z[b])
        merged = np.average(np.logaddexp(0, avg) - ds.y * avg, weights=ds.weight)
        rows.append(
            dict(kind=kind, left=a, right=b, oof_gain=0.5 * (nll[a] + nll[b]) - merged)
        )
    metrics = {
        "sd": float(xy.std()),
        "shares": {
            "+".join(FACTORS[i] for i in term): float(v / parts.sum())
            for term, v in zip(TERMS, parts, strict=True)
        },
    }
    return nll, metrics, pd.DataFrame(rows)


def main():
    verify_checkpoints()
    cv = CalibrationCV()
    values, files = inputs(cv, BASE / "factors")
    summary, tables = analyze(cv.val, values, cv.family)
    nll, summary["scalar_oof"], extra = calibrated(cv, values)
    tables["runs"]["oof"] = tables["runs"].cell.map(nll)
    tables["contrasts"] = tables["contrasts"].merge(
        extra, on=["kind", "left", "right"], validate="one_to_one"
    )
    for key, group in extra.groupby("kind"):
        summary["contrasts"][key]["oof_gain"] = float(group.oof_gain.mean())
    out = BASE / "anova"
    out.mkdir(parents=True, exist_ok=True)
    summary.update(
        files=files, protocol_sha256=_sha(p4.SPLIT_INFO), script=_sha(Path(__file__))
    )
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for mode in ("shape", "raw"):
        print(mode, summary[mode])
    print(pd.DataFrame(summary["contrasts"]).T.to_string())


if __name__ == "__main__":
    main()
