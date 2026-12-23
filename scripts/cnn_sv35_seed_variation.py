"""Trace seed-dependent predictions from S warm-up to H60, on SV35 val only."""

from __future__ import annotations

from itertools import combinations, permutations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_calibration import CalibrationCV, _sha, p4, study  # noqa: E402
from scripts.cnn_sv35_ensemble import correct, loss, sensitivity  # noqa: E402

OUT = p4.RUN_DIR / "seeds/variation"
STAGES = ("S", "H60")


def inputs(cv, arm):
    """Read only the requested val CSV, matched checkpoint and protocol metadata."""
    if cv.val.split != "val" or arm not in STAGES:
        raise ValueError("Expected S or H60 validation outputs")
    scores, slopes, files = [], [], []
    for s in study.SEEDS:
        plan = p4.manifest()["plans"][str(s)]
        folder = study.ROOT / str(s) / ("S/warm" if arm == "S" else "H60")
        row = json.loads((folder / "result.json").read_text())
        checkpoint = folder / "final.pt"
        path = folder / "val_scores.csv"
        if (
            row["protocol_sha256"] != _sha(p4.SPLIT_INFO)
            or row["arm"] != arm
            or row["seed"] != s
            or row["cache_sha256"] != cv.index_sha
            or row["schedule_sha256"] != plan["sha256"]
            or [row["steps"], row["views"]] != plan["warm" if arm == "S" else "end"]
            or row["sv"]
            or row["od_input"] != "head"
            or row["scale"] != 0.4
            or row["val_scores_sha256"] != _sha(path)
            or row["checkpoint_sha256"] != _sha(checkpoint)
            or (
                arm == "H60"
                and row["warm_sha256"] != _sha(study.ROOT / str(s) / "S/warm/final.pt")
            )
        ):
            raise ValueError(f"Inconsistent input at {folder}")
        values = cv.read_scores(path)
        measured = cv.val.evaluate(dict(zip(cv.val.ids, values, strict=True)))
        for k, v in measured.items():
            np.testing.assert_allclose(v, row["validation"][k], atol=1e-9, rtol=0)
        checkpoint_data = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if not checkpoint_data["config"].items() <= row.items():
            raise ValueError("Checkpoint and result disagree")
        slopes.append(float(checkpoint_data["model"]["od_slope"]))
        scores.append(values)
        files.append(
            dict(
                seed=s,
                checkpoint=_sha(checkpoint),
                val_scores=_sha(path),
                result=_sha(folder / "result.json"),
                scale=row["scaler"],
            )
        )
    return np.stack(scores), np.asarray(slopes), files


def support(ds):
    """Each endpoint receives half of the pair weight, once per comparable record."""
    weights = sum(
        np.bincount(i, weights=ds.weight * 0.5, minlength=len(ds.ids))
        for i in (ds.ia, ds.ib)
    )
    rows = ds.rows
    counted = rows[rows.groupby("player_id").beatmap_id.transform("size") > 1]
    ref = counted.beatmap_id.value_counts().reindex(ds.ids, fill_value=0).to_numpy()
    np.testing.assert_allclose(weights, ref, rtol=0, atol=1e-8)
    return ref


def residual(x):
    return x - x.mean(0)


def normalize(d, w):
    """Normalize pair margins per seed. Decompose raw dispersion by pairwise distances."""
    norm = np.sqrt(np.average(d * d, weights=w, axis=1))
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Expected a positive margin scale in each seed")
    z = d / norm[:, None]
    # E_s ||d_s - mean(d)||² = sum_{s<t} ||d_s-d_t||² / n².
    angle = (
        sum(
            norm[s] * norm[t] * np.average((z[s] - z[t]) ** 2, weights=w)
            for s, t in combinations(range(len(d)), 2)
        )
        / len(d) ** 2
    )
    total = np.average(d.var(0), weights=w)
    np.testing.assert_allclose(total, angle + norm.var(), atol=1e-13, rtol=1e-12)
    return z, dict(
        rms=norm.tolist(),
        raw_variance=total,
        shape_variance=angle,
        scale_variance=norm.var(),
        aligned_variance=np.average(z.var(0), weights=w),
    )


def gap_parts(z):
    """Split the NLL gap into dispersion of absolute margins and sign cancellation."""

    def g(x):
        return np.logaddexp(0.5 * x, -0.5 * x)

    all_positive = g(np.abs(z).mean(0))
    size = g(z).mean(0) - all_positive
    direction = all_positive - g(z.mean(0))
    if min(size.min(), direction.min()) < -1e-12:
        raise ValueError("Invalid gap decomposition")
    return size, direction


def projection(a, b, w):
    """Both arrays are seed-centered before this call. A single common coefficient."""
    source, target, cross = [
        np.average(x.mean(0), weights=w) for x in (a * a, b * b, a * b)
    ]
    corr = cross / np.sqrt(source * target)
    return dict(
        S_rms=np.sqrt(source),
        H60_rms=np.sqrt(target),
        corr=corr,
        slope=cross / source,
        r2=corr * corr,
    )


def projection_diagnostics(cv, a, b):
    """Hold the normalizations fixed when dropping one family or estimating the slope."""
    ds = cv.val
    w = ds.weight
    result = projection(a, b, w)
    permutations_out = {}
    for perm in permutations(range(len(a))):
        permutations_out["".join(map(str, perm))] = projection(a, b[list(perm)], w)[
            "corr"
        ]
    result["permute_H60"] = permutations_out
    summary = np.stack([(x.mean(0) * w) for x in (a * a, b * b, a * b)])

    def rows_removed(col):
        left, right = cv.family[ds.ia], cv.family[ds.ib]
        _, codes = np.unique(np.r_[left, right], return_inverse=True)
        i, j = np.split(codes, 2)
        n = codes.max() + 1
        return col.sum() - np.bincount(i, col, n) - np.bincount(j, col * (i != j), n)

    u, v, c = [rows_removed(x) for x in summary]
    corr = c / np.sqrt(u * v)
    result["family_leave_one_corr"] = [corr.min(), corr.max()]
    for by in ("family", "account"):
        coeff = np.full(len(w), np.nan)
        for _, fit, ev in cv.folds[by]:
            coeff[ev] = summary[2, fit].sum() / summary[0, fit].sum()
        result["out_of_fold_" + by + "_r2"] = 1 - np.average(
            ((b - a * coeff) ** 2).mean(0), weights=w
        ) / np.average((b * b).mean(0), weights=w)
    return result


def stage(cv, arm, chart_weights):
    ds = cv.val
    raw, od, hashes = inputs(cv, arm)
    x = raw[:, ds.ib] - raw[:, ds.ia]
    aligned, details = normalize(x, ds.weight)
    center = np.average(raw, weights=chart_weights, axis=1)
    chart = (raw - center[:, None]) / np.array(details["rms"])[:, None]
    np.testing.assert_allclose(chart[:, ds.ib] - chart[:, ds.ia], aligned, atol=1e-12)
    scale = hashes[0]["scale"]
    if any(f["scale"] != scale for f in hashes):
        raise ValueError("OD normalization changed between seeds")
    od_z = (p4.chart_table().loc[ds.ids].od.to_numpy() - scale["mean"]) / scale["std"]
    # Replace each readout slope by the three-seed mean. Freeze every other term.
    common = x - (od - od.mean())[:, None] * (od_z[ds.ib] - od_z[ds.ia])
    _, cf = normalize(common, ds.weight)
    details.update(inputs=hashes, od_slopes=od.tolist(), common_od=cf)
    slopes = np.stack(
        [cv.crossfit(r, include_length=False)["global_beta"] for r in raw]
    )
    z = x * slopes
    amp, cancel = gap_parts(z)
    solo = loss(z, ds.y).mean(0)
    avg = loss(z.mean(0), ds.y)
    np.testing.assert_allclose(amp + cancel, solo - avg, atol=1e-12)
    ensemble = cv.crossfit(raw.mean(0), include_length=False)
    signs = np.sign(z)
    same = (signs == signs[0]).all(0)
    exact = dict(
        single=solo,
        mean_logit=avg,
        mean_raw_recalibrated=ensemble["global_loss"],
        acc=correct(z, ds.y).mean(0),
        acc_avg=correct(z.mean(0), ds.y),
        disagree=~same,
        gap=solo - avg,
        amplitude=amp,
        cancellation=cancel,
        consensus_gap=(solo - avg) * same,
        disagreement_gap=(solo - avg) * ~same,
    )
    details["record"] = {k: np.average(v, weights=ds.weight) for k, v in exact.items()}
    details["sensitivity"] = sensitivity(
        ds,
        cv.family,
        exact,
        [("single", "mean_logit"), ("single", "mean_raw_recalibrated")],
    )
    return details, exact, residual(aligned), residual(chart)


def chart_groups(profile):
    masks = {"all": np.ones(len(profile), bool)}
    fields = {
        "duration_s": [120.0, 240.0],
        "notes_per_s": [5.0, 10.0, 15.0, 20.0],
        "support": [1, 4, 19],
        "od": [7.0, 8.0],
        "sv_notes": [0],
    }
    for key, cut in fields.items():
        codes = np.searchsorted(cut, profile[key])
        for i in range(len(cut) + 1):
            label = f"{key}_({([-np.inf] + cut)[i]},{(cut + [np.inf])[i]}]"
            masks[label] = codes == i
    high = profile.notes_per_s.to_numpy() > 15
    omit = profile.beatmapset_id.isin(profile.nlargest(3, "H60_mass").beatmapset_id)
    for tag, sel in list(masks.items()):
        if tag == "all" or tag.startswith("duration_"):
            masks[tag + "_dense"] = high & sel
            masks[tag + "_other"] = ~high & sel
    masks["after_top3_dense"] = high & ~omit.to_numpy()
    masks["after_top3_other"] = ~high & ~omit.to_numpy()
    for label, m in masks.items():
        m &= profile.support.to_numpy() > 0
        if not m.any():
            continue
        sub = profile[m]
        w = sub.support.to_numpy()
        var = sub.H60_sd.to_numpy() ** 2
        value = np.average(var, weights=w)
        total = np.sum(profile.H60_sd**2 * profile.support)
        yield dict(
            group=label,
            charts=len(w),
            mass=w.sum() / profile.support.sum(),
            S_rms=np.sqrt(np.average(sub.S_sd**2, weights=w)),
            H60_rms=np.sqrt(value),
            H60_chart_equal_rms=np.sqrt(var.mean()),
            H60_share=np.dot(w, var) / total,
        )


def comparisons(cv, metrics, contrasts, profile):
    ds = cv.val
    masks = {k: cv.masks[k] for k in ("all", *study.CELLS, "zero", "exposed")}
    dense = profile.notes_per_s.to_numpy() > 15
    count = dense[ds.ia].astype(int) + dense[ds.ib]
    masks.update({f"dense_{i}": count == i for i in range(3)})
    omit = profile.beatmapset_id.isin(
        profile.nlargest(3, "H60_mass").beatmapset_id
    ).to_numpy()
    masks["after_top3"] = ~(omit[ds.ia] | omit[ds.ib])
    for s in (True, False):
        for h in (True, False):
            label = (
                "S_" + ("split" if s else "same") + "_H60_" + ("split" if h else "same")
            )
            masks[label] = (metrics["S"]["disagree"] == s) & (
                metrics["H60"]["disagree"] == h
            )
    for label, m in masks.items():
        w = ds.weight[m]
        row = dict(group=label, pairs=int(m.sum()), mass=w.sum() / ds.weight.sum())
        for a in STAGES:
            row.update(
                {
                    a + "_" + k: np.average(v[m], weights=w)
                    for k, v in metrics[a].items()
                }
            )
        row.update(projection(contrasts["S"][:, m], contrasts["H60"][:, m], w))
        row["share_of_gap"] = (
            row["H60_gap"]
            * row["mass"]
            / np.average(metrics["H60"]["gap"], weights=ds.weight)
        )
        yield row


def main():
    cv = CalibrationCV()
    ds = cv.val
    weights = support(ds)
    table = p4.chart_table().loc[ds.ids]
    profile = pd.DataFrame(
        dict(
            beatmap_id=ds.ids,
            beatmapset_id=cv.family,
            duration_s=cv.frames / 100,
            notes_per_s=table.notes.to_numpy() * 100 / cv.frames,
            od=table.od.to_numpy(),
            sv_notes=table.exposed.to_numpy(),
            support=weights,
        )
    )
    details, metrics, d, c = {}, {}, {}, {}
    for a in STAGES:
        details[a], metrics[a], d[a], c[a] = stage(cv, a, weights)
        profile[a + "_sd"] = np.sqrt((c[a] ** 2).mean(0))
        for s in study.SEEDS:
            profile[f"{a}_{s}_residual"] = c[a][s]
    details["pairs"] = projection_diagnostics(cv, d["S"], d["H60"])
    details["charts"] = projection(c["S"], c["H60"], weights)
    details["counts"] = dict(
        charts=len(ds.ids),
        compared_charts=int(sum(weights > 0)),
        pairs=len(ds.y),
        records=int(sum(weights)),
        fold_seed=cv.fold_seed,
    )
    details["variance_change"] = sensitivity(
        ds, cv.family, {a: (d[a] ** 2).mean(0) for a in STAGES}, [("S", "H60")]
    )
    profile["H60_mass"] = profile.H60_sd**2 * weights
    profile["H60_mass"] /= profile.H60_mass.sum()
    OUT.mkdir(parents=True, exist_ok=True)
    profile.sort_values("H60_mass", ascending=False).to_csv(
        OUT / "charts.csv", index=False
    )
    pd.DataFrame(chart_groups(profile)).to_csv(OUT / "chart_groups.csv", index=False)
    pd.DataFrame(comparisons(cv, metrics, d, profile)).to_csv(
        OUT / "comparisons.csv", index=False
    )
    (OUT / "summary.json").write_text(
        json.dumps(details, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(details["pairs"], indent=2))


if __name__ == "__main__":
    main()
