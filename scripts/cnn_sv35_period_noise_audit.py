"""Post-hoc accounting of unmodified A995 ensemble losses, with cross-checked period flags."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_period_ensemble as ens, cnn_sv35_ha50_link as ha
from scripts import cnn_sv35_combo92_eval as noise

base = ens.base
root = ens.root / "ensemble"
arms = "ABC"


def flags(ds, ref):
    rows = ds.rows
    groups = rows.groupby("player_id", sort=False)
    seg = groups.ngroup().to_numpy()
    a, b = np.concatenate(
        [ix[np.array(np.triu_indices(len(ix), 1))] for ix in groups.indices.values() if len(ix) > 1],
        axis=1,
    )
    ids = rows.beatmap_id.map(ds.pos).to_numpy()
    np.testing.assert_array_equal(ids[a], ds.ia)
    np.testing.assert_array_equal(ids[b], ds.ib)
    ell = rows.loss.to_numpy(float)
    np.testing.assert_array_equal(0.5 + 0.5 * np.sign(ell[b] - ell[a]), ds.y)
    diff = ref[ds.ib] - ref[ds.ia]
    g = abs(diff)
    rev = diff * (ds.y - 0.5) < 0
    far = rev & (g >= 6)
    t = seg[a]

    def sum_and_held(v):
        total = np.bincount(t, weights=v)[t]
        inc = np.bincount(np.r_[a, b], weights=np.tile(v, 2))
        rest = total - inc[a] - inc[b] + v
        assert np.all(rest >= -1e-9 * np.maximum(total, 1))
        return total, np.maximum(rest, 0)

    count, count_rest = sum_and_held(far.astype(float))
    weight, weight_rest = sum_and_held(np.where(rev, 5.0**g, 0))
    p = rows.n_plays.to_numpy()
    denom = np.bincount(seg, weights=p)[t]
    score = weight / denom
    score_rest = weight_rest / np.maximum(1.0, denom - p[a] - p[b])
    can_check = np.bincount(seg)[t] >= 4

    def rules(n, s):
        return {"B": (n > 0) | (s > 350), "C": s > 120}

    raw = rules(count, score)
    held = rules(count_rest, score_rest)
    assert all(not (m & ~can_check).any() for m in held.values())
    return t, raw, held, can_check, rev & (g >= 3)


def majority(ds, scores):
    """Auxiliary target only. One majority vote per base account, equal weight per chart pair."""
    n = len(ds.ids)
    u, v = np.minimum(ds.ia, ds.ib).astype(np.int64), np.maximum(ds.ia, ds.ib).astype(np.int64)
    pair = u * n + v
    oriented = (2 * ds.y - 1) * np.where(ds.ia == u, 1, -1)
    stride = int(ds.account.max()) + 1
    key, idx = np.unique(pair * stride + ds.account, return_inverse=True)
    vote = np.sign(np.bincount(idx, weights=oriented))
    keys, group = np.unique(key // stride, return_inverse=True)
    n_voters = np.bincount(group, weights=abs(vote))
    sign = np.sign(np.bincount(group, weights=vote))
    guesses = {}
    for arm in arms:
        d = scores.loc[ds.ids, arm].to_numpy()
        guesses[arm] = np.sign(d[keys % n] - d[keys // n])
    out = {}
    for minimum in (5, 10):
        mask = (n_voters >= minimum) & (sign != 0)
        summary = out[str(minimum)] = dict(pairs=int(mask.sum()))
        for arm in arms:
            correct = guesses[arm] == sign
            base_correct = guesses["A"] == sign
            summary[arm] = dict(
                accuracy=float(np.mean(correct[mask])),
                wins=int((mask & correct & ~base_correct).sum()),
                losses=int((mask & ~correct & base_correct).sum()),
            )
    return out


def diagnostic(part, locked=None):
    ds = base.p4.evaluation(part)
    scores, source = ens.load(part)
    original = ens.read(root / f"{part}.json")
    assert original["inputs"] == source
    fam = base.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(base.cv.make_folds(ds, fam, "family")) if part == "val" else None
    ref, hashes = ha.load(ds, base.p4.ChartCache().frames)
    period, raw, held, can_check, far = flags(ds, ref["ensemble"])
    w = ds.weight / ds.weight.sum()
    y = ds.y
    metrics = {}
    floor_beta = {}
    for arm in arms:
        d = scores.loc[ds.ids, arm].to_numpy()
        x = d[ds.ib] - d[ds.ia]
        z, b = base.logits(ds, x, folds, None if part == "val" else locked["beta"][arm])
        np.testing.assert_allclose(b, original["full"]["beta"][arm], rtol=0, atol=1e-12)
        nll = np.logaddexp(0, z) - y * z
        acc = ((1 + np.sign(z)) / 2 == y).astype(float)
        np.testing.assert_allclose(
            [w @ nll, w @ acc],
            [original["full"]["all"]["metrics"][arm + k] for k in ("", "_acc")],
            atol=1e-11,
            rtol=0,
        )
        metrics[arm] = dict(nll=nll, acc=acc)
        if part == "val":
            floor_beta[arm] = noise.fit(x, y, ds.weight, 0.015)
        else:
            floor_beta[arm] = locked["floor_beta"][arm]
            metrics[arm]["floor"] = noise.losses(x, y, floor_beta[arm], 0.015)
    results = dict(
        majority=majority(ds, scores),
        ha50=hashes,
        beta=original["full"]["beta"],
        floor_beta=floor_beta,
        all={a: {k: float(w @ v) for k, v in m.items()} for a, m in metrics.items()},
    )
    for arm in "BC":
        fields = {k: v - metrics["A"][k] for k, v in metrics[arm].items()}
        flagged = raw[arm]
        cross = held[arm]
        checks = dict(
            flag=flagged,
            other=~flagged,
            held=cross,
            rest=~cross,
            checked_other=can_check & ~cross,
            insufficient=~can_check,
            far_reversal=far,
            remainder=~far,
        )
        out = results[arm] = {}
        for name, m in checks.items():
            group = out[name] = dict(
                n=int(m.sum()),
                periods=int(np.unique(period[m]).size),
                accounts=int(np.unique(ds.account[m]).size),
                share=float(w[m].sum()),
            )
            if not m.any():
                continue
            for k, v in fields.items():
                group[k] = dict(
                    delta=float(np.average(v[m], weights=w[m])), contribution=float(w[m] @ v[m])
                )
            if name in ("other", "rest", "checked_other"):
                pairs = [(k, "zero") for k in fields]
                ci = ens.length.account_intervals(
                    ds.account[m],
                    w[m],
                    dict(zero=np.zeros(m.sum()), **{k: v[m] for k, v in fields.items()}),
                    pairs,
                    2000,
                )
                for k in fields:
                    group[k]["ci"] = ci[k + "-zero"]
        for k, v in fields.items():
            for a, b in (("flag", "other"), ("held", "rest"), ("far_reversal", "remainder")):
                np.testing.assert_allclose(
                    out[a][k]["contribution"] + out[b][k]["contribution"], w @ v, atol=1e-12, rtol=0
                )
    return results


if __name__ == "__main__":
    path = root / "noise_diagnostic.json"
    val = diagnostic("val")
    print("val", val["all"], flush=True)
    test = diagnostic("test", val)
    print("test", test["all"], flush=True)
    base.train.dump(path, dict(val=val, test=test))
