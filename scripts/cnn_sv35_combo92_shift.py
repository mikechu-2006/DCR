"""Post-hoc accounting for Combo92. No fits or changes to the locked test set."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_combo92_eval as ev,
    cnn_sv35_combo92_gap as gap,
    cnn_sv35_ha50_link as ha,
    cnn_sv35_open_bounds as bounds,
)

p4, root = ev.p4, ev.data.ROOT


def bands(g):
    return {
        "lt1": g < 1,
        "1to3": (g >= 1) & (g < 3),
        "3to6": (g >= 3) & (g < 6),
        "ge6": g >= 6,
    }


def stages(part, archive):
    """Align records by account, time window and chart, then reconstruct each pair law."""
    assert part in ("train", "val")
    rows = bounds.nocap.load_records(part)
    loss = rows.loss.to_numpy(float)
    high = loss < bounds.CAP
    low = loss >= np.log1p(-0.92)
    combo, edges = ev.data.load(part)
    target_count, target_mass = len(edges), edges.weight.sum()
    del edges
    keep = rows.set_index(bounds.KEY).index.isin(combo.set_index(bounds.KEY).index)
    for source, mask in [(p4.load_records(part), ~high), (combo, keep)]:
        base = rows[mask].set_index(bounds.KEY, verify_integrity=True).loss.sort_index()
        aligned = source.set_index(bounds.KEY, verify_integrity=True).loss.sort_index()
        assert base.index.equals(aligned.index)
        np.testing.assert_array_equal(base, aligned)
    assert not (keep & low).any()
    by = rows.groupby(bounds.KEY[:2], sort=False)
    groups = [idx for idx in by.indices.values() if len(idx) > 1]
    seg = by.ngroup().to_numpy()
    masks = dict(old=~high, floor=~(high | low), restored=~low, combo=keep)
    counts = {k: np.bincount(seg, weights=ok) for k, ok in masks.items()}
    if part == "train":
        d = rows.beatmap_id.map(gap.train_scores()).to_numpy()
        assert np.isfinite(d).all()
        totals = {}
    else:
        pred, proof = ev.predictions(["old", "BT", "Gentle"], "val")
        assert all(archive["val_proof"][k] == v for k, v in proof.items())
        scores = {k: rows.beatmap_id.map(v).to_numpy() for k, v in pred.items()}
        assert np.isfinite(list(scores.values())).all()
        blocks = []
    for i, j in bounds.pair_blocks(groups):
        allow = ~(high[i] & high[j])
        i, j = i[allow], j[allow]
        single = high[i] | high[j]
        w = {
            k: np.where(ok[i] & ok[j], 2 / np.maximum(counts[k][seg[i]] - 1, 1), 0.0)
            for k, ok in masks.items()
        }
        common = (w["combo"] > 0) & ~single
        w.update(
            old_common=w["old"] * common,
            new_common=w["combo"] * common,
            new_single=w["combo"] * single,
            removed=w["restored"] * (w["combo"] == 0),
        )
        if part == "val":
            blocks.append((i, j, w))
            continue
        z = d[j] - d[i]
        g = abs(z)
        y = 0.5 + 0.5 * np.sign(loss[j] - loss[i])
        reverse = z * (y - 0.5) < 0
        grad = abs(expit(z) - y)
        w["gentle"] = w["combo"] * gap.preference(g, "gentle")
        for name, weight in w.items():
            t = totals.setdefault(name, {})
            for band, m in dict(
                all=weight > 0, far=g >= 3, extreme=g >= 6, medium=(g >= 1) & (g < 1.5)
            ).items():
                mass = weight * m
                t.setdefault(band, np.zeros(5))[:] += [
                    np.count_nonzero(mass),
                    np.count_nonzero(mass * reverse),
                    mass.sum(),
                    mass @ reverse,
                    mass @ grad,
                ]
    if part == "train":
        out = {}
        for name, t in totals.items():
            out[name] = {}
            for band, (n, nrev, mass, rev, grad) in t.items():
                if mass:
                    out[name][band] = dict(
                        pairs=int(n),
                        reversed=int(nrev),
                        mass=float(mass),
                        flip=float(rev / mass),
                        abs_grad=float(grad),
                    )
    else:
        a, b, weights = zip(*blocks, strict=True)
        i, j = np.concatenate(a), np.concatenate(b)
        y = 0.5 + 0.5 * np.sign(loss[j] - loss[i])
        out = {}
        for name in weights[0]:
            w = np.concatenate([v[name] for v in weights])
            m = w > 0
            info = out[name] = dict(pairs=int(m.sum()), mass=float(w.sum()), models={})
            for model, d in scores.items():
                x = d[j[m]] - d[i[m]]
                beta = ev.fit(x, y[m], w[m], 0.0)
                info["models"][model] = dict(
                    beta=float(beta), acc=float(np.average((1 + np.sign(x)) / 2 == y[m], weights=w[m]))
                )
                if name in ("old", "combo"):
                    src = "a995" if name == "old" else "combo"
                    np.testing.assert_allclose(
                        beta, archive["validation"]["full"][src]["models"][model]["beta"], atol=1e-9, rtol=0
                    )
    end = out["combo"]["all"] if part == "train" else out["combo"]
    assert end["pairs"] == target_count
    np.testing.assert_allclose(end["mass"], target_mass)
    return out


def schedules():
    """Actual loss mass, including within-group and per-update normalization."""
    scores = gap.train_scores().to_dict()
    result = {}
    for key, folder in (("old", None), ("BT", "plans"), ("Gentle", "gentle_plan")):
        cfg = json.loads((ev.export.folder(key) / "config.json").read_text())
        plan = p4.training_plan(1) if folder is None else ev.data.archive.unpack(root / folder / "1.npz")
        assert ev.train.plan_digest(plan) == cfg["schedule"]
        steps = []
        for ids, i, j, y, w in plan:
            d = np.array([scores[k] for k in ids])
            steps.append((d[j] - d[i], y, w))
        z, y, w = [np.concatenate(v).astype(float) for v in zip(*steps, strict=True)]
        assert len(z) == cfg["total_views"] and np.isclose(w.sum(), len(plan))
        w /= w.sum()
        reverse = z * (y - 0.5) < 0
        grad = w * abs(expit(z) - y)
        result[key] = {}
        for name, m in dict(all=np.ones(len(z), bool), **bands(abs(z))).items():
            result[key][name] = dict(
                count=int(m.sum()),
                mass=float(w[m].sum()),
                reversed=int(reverse[m].sum()),
                flip_mass=float(w[m & reverse].sum()),
                gradient_share=float(grad[m].sum() / grad.sum()),
            )
    return result


def contribution(w, diff, fa, fb):
    """Return the aggregate change and its range when any single family is removed."""

    def involved(values):
        same = fa == fb
        return np.bincount(fa, weights=values, minlength=n) + np.bincount(
            fb[~same], weights=values[~same], minlength=n
        )

    n = max(fa.max(), fb.max()) + 1
    weighted = w * diff
    loo = (weighted.sum() - involved(weighted)) / (w.sum() - involved(w))
    return dict(delta=float(weighted.sum() / w.sum()), loo=[float(loo.min()), float(loo.max())])


def heldout(archive):
    ds = p4.evaluation("test")
    scores, proof = ev.predictions(list(ev.FLOORS), "test")
    assert proof == archive["test_proof"]
    ha50, hashes = ha.load(ds, p4.ChartCache().frames)
    z = ha50["ensemble"][ds.ib] - ha50["ensemble"][ds.ia]
    family = np.unique(p4.chart_table().loc[ds.ids].beatmapset_id, return_inverse=True)[1]
    fa, fb = family[ds.ia], family[ds.ib]
    rows = ds.rows
    a, b = np.concatenate(
        [
            idx[np.array(np.triu_indices(len(idx), 1))]
            for idx in rows.groupby("player_id", sort=False).indices.values()
            if len(idx) > 1
        ],
        axis=1,
    )
    ids = rows.beatmap_id.map(ds.pos).to_numpy()
    loss = rows.loss.to_numpy(float)
    np.testing.assert_array_equal(ids[a], ds.ia)
    np.testing.assert_array_equal(ids[b], ds.ib)
    np.testing.assert_array_equal(0.5 + 0.5 * np.sign(loss[b] - loss[a]), ds.y)
    low = np.maximum(loss[a], loss[b]) >= np.log1p(-0.92)
    rev = (ds.y - 0.5) * z < 0
    far = abs(z) >= 3
    partitions = dict(
        gap=bands(abs(z)),
        floor=dict(low=low, retained_range=~low),
        direction=dict(near=~far, far_reversed=far & rev, far_other=far & ~rev),
    )
    w = ds.weight / ds.weight.sum()
    metrics = {}
    for arm, frame in scores.items():
        x = ev.values(frame, ds)
        metrics[arm] = dict(acc=((1 + np.sign(x)) / 2 == ds.y).astype(float))
        for src in ["a995", "combo"]:
            beta = archive["validation"]["full"][src]["models"][arm]["beta"]
            metrics[arm][src] = ev.losses(x, ds.y, beta, ev.FLOORS[arm])
            ref = archive["test"]["full"]["all"]["models"][src + "_" + arm]
            np.testing.assert_allclose(
                [w @ metrics[arm][src], w @ metrics[arm]["acc"]],
                [ref["nll"], ref["accuracy"]],
                atol=1e-12,
                rtol=0,
            )
    out = dict(ha50=hashes, groups={}, contrasts={})
    for partition, groups in partitions.items():
        assert np.all(np.sum(list(groups.values()), axis=0) == 1)
        out["groups"][partition] = {}
        for name, m in groups.items():
            out["groups"][partition][name] = dict(
                pairs=int(m.sum()),
                mass=float(w[m].sum()),
                flip=float(w[m & rev].sum() / w[m].sum()),
                models={
                    arm: {k: float(np.average(v[m], weights=w[m])) for k, v in fields.items()}
                    for arm, fields in metrics.items()
                },
            )
    for left, right in ev.CONTRASTS:
        contrasts = out["contrasts"][left + "-" + right] = {}
        for name, field, baseline in [
            ("ranking", "acc", "acc"),
            ("training", "a995", "a995"),
            ("calibration", "combo", "a995"),
            ("both", "combo", "a995"),
        ]:
            ref = left if name == "calibration" else right
            diff = metrics[left][field] - metrics[ref][baseline]
            summary = contrasts[name] = contribution(w, diff, fa, fb)
            for part, groups in partitions.items():
                summary[part] = {k: float((w[m] * diff[m]).sum()) for k, m in groups.items()}
                np.testing.assert_allclose(sum(summary[part].values()), summary["delta"], atol=1e-12)
        np.testing.assert_allclose(
            contrasts["both"]["delta"],
            contrasts["training"]["delta"] + contrasts["calibration"]["delta"],
        )
    return out


if __name__ == "__main__":
    path = root / "evaluation.json"
    result = dict(
        source=ev.train.digest(path),
        train=schedules(),
        stages={part: stages(part, json.loads(path.read_text())) for part in ("train", "val")},
        test=heldout(json.loads(path.read_text())),
    )
    ev.train.dump(root / "shift.json", result)
    print(result["stages"]["val"])
