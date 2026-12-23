"""Couple the original A995 sampler to all speed-specific training records."""

from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_htdt_data as data, cnn_sv35_period_plan as parent

ROOT, TAG, p4, train = data.ROOT, data.TAG, data.p4, parent.train
PLAN = ROOT / "plans"
LABELS = ("NM", "DT", "HT")


def records():
    base = p4.load_records("train").sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    extra = pd.read_parquet(data.LOCAL / "mods.parquet")
    assert extra.user.isin(base.player_id_base).all() and extra.chart.isin(base.beatmap_id).all()
    assert extra.n_plays.ge(2).all() and extra.rate.isin([1, 2]).all()
    assert (extra.loss.astype(float) >= np.log1p(-0.995)).all() and (
        extra.loss.astype(float) < np.log1p(-0.9)
    ).all()
    old = base[["player_id_base", "player_seg", "beatmap_id", "loss"]].copy()
    old.columns = ["user", "seg", "chart", "loss"]
    rows = pd.concat([old.assign(rate=0), extra[old.columns.tolist() + ["rate"]]], ignore_index=True)
    assert not rows.duplicated(["user", "seg", "chart", "rate"]).any()
    assert rows.chart.max() < TAG
    rows["id"] = rows.chart.astype("int64") + rows.rate * TAG
    return rows, len(old)


def inventory(rows):
    counts = rows.groupby(["user", "seg", "rate"]).size().unstack(fill_value=0)
    n = counts.sum(axis=1)
    pairs, mass = {}, {}
    for i in range(3):
        for j in range(i, 3):
            label = LABELS[i] + "-" + LABELS[j]
            edges = counts[i] * counts[j] if i != j else counts[i] * (counts[i] - 1) // 2
            pairs[label] = int(edges.sum())
            mass[label] = float((2 * edges / (n - 1).clip(lower=1)).sum() / n[n > 1].sum())
    assert pairs["NM-NM"] == p4.manifest()["coverage"]["train"]["pairs"]
    np.testing.assert_allclose(sum(mass.values()), 1.0)
    repeated = rows.groupby(["user", "seg", "chart"]).size()
    return dict(
        pairs=pairs,
        mass=mass,
        same_chart_cross_rate=int((repeated * (repeated - 1) // 2).sum()),
        comparable=int(n[n > 1].sum()),
        periods=int((n > 1).sum()),
    )


def couple(rows, cut, seed, steps):
    # Rows start with exactly the original player_id then beatmap_id order.
    groups = sorted(rows.groupby(["user", "seg"], sort=False).indices.values(), key=lambda ix: ix[0])
    n = np.array(list(map(len, groups)))
    old = np.array([np.sum(idx < cut) for idx in groups])
    original = np.flatnonzero(old >= 2)
    assert np.array_equal(np.concatenate([idx[idx < cut] for idx in groups]), np.arange(cut))
    orig_mass = np.where(old >= 2, old, 0)
    full_mass = np.where(n >= 2, n, 0)
    diff = full_mass - orig_mass
    rng = np.random.default_rng(seed)
    aux = np.random.default_rng([20261220, 35, seed])
    prob = orig_mass[original] / orig_mass.sum()
    # Mixture: old segment mass plus the extra comparable record mass.
    other = aux.choice(len(groups), size=(steps, 4), p=diff / diff.sum())
    share = aux.random((steps, 4)) < orig_mass.sum() / full_mass.sum()
    charts, loss = rows.id.to_numpy(), rows.loss.to_numpy(float)
    A, B = [], []
    same = 0
    for step in range(steps):
        a, b = [], []
        for slot, g in enumerate(rng.choice(len(original), size=4, replace=True, p=prob)):
            h = original[g]
            ix = groups[h]
            r = ix[rng.choice(old[h], size=min(6, old[h]), replace=False)]
            a.append(r)
            if not share[step, slot]:
                j = other[step, slot]
                draw = aux.choice(groups[j], size=min(6, n[j]), replace=False)
            elif n[h] == old[h]:
                draw = r
            else:
                # Uniform subset from the union, maximally retaining the old group.
                k = min(6, n[h])
                m = aux.hypergeometric(n[h] - old[h], old[h], k)
                draw = np.r_[r[: k - m], aux.choice(ix[old[h] :], size=m, replace=False)]
            same += int(np.array_equal(draw, r))
            b.append(draw)
        A.append(parent.batch(a, charts, loss))
        B.append(parent.batch(b, charts, loss))
    return A, B, same


def main():
    os.umask(0o077)
    PLAN.mkdir(parents=True, exist_ok=True)
    rows, cut = records()
    meta = dict(
        protocol=p4.PROTOCOL,
        manifest=train.digest(p4.SPLIT_INFO),
        original=p4.manifest()["coverage"]["train"]["rows_sha256"],
        train=p4.rows_hash(rows),
        data_source=train.digest(data.__file__),
        source=train.digest(__file__),
        sources=json.loads((ROOT / "sources.json").read_text()),
        inventory=inventory(rows),
        plans={},
    )
    print(meta["inventory"], flush=True)
    for seed in range(3):
        ref = p4.manifest()["plans"][str(seed)]
        steps = [ref[key][0] for key in ("warm", "end")]
        A, B, same = couple(rows, cut, seed, steps[-1])
        assert train.plan_digest(A) == ref["sha256"]
        desc = parent.save(PLAN / f"{seed}.npz", B, steps)
        desc.update(
            baseline=ref["sha256"],
            shared=same,
            slots=steps[-1] * 4,
            baseline_forwards=sum(len(z[0]) for z in A),
        )
        rates = np.concatenate([np.asarray(g)[np.stack([a, b], 1)] // TAG for g, a, b, _, _ in B])
        w = np.concatenate([z[4] for z in B]).astype(float)
        desc["mod_pairs"] = int((rates.max(1) > 0).sum())
        desc["mod_mass"] = float(w[rates.max(1) > 0].sum() / w.sum())
        desc["speed_forwards"] = np.bincount(np.concatenate([z[0] for z in B]) // TAG).tolist()
        assert all(desc["speed_forwards"]) and all(abs(x[4].sum() - 1.0) < 1e-5 for x in B)
        meta["plans"][str(seed)] = desc
        print(seed, desc, flush=True)
    train.dump(PLAN / "plans.json", meta)


if __name__ == "__main__":
    main()
