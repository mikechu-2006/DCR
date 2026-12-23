"""Audit the fixed 50x10k runs, lock OOF validation, then evaluate the predeclared grid."""

import argparse
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_threshold50_train as t
from scripts import cnn_sv35_old90_eval as e, cnn_sv35_factor_eval as factor

ROOT = t.ROOT
SEEDS = ("0", "1", "2")
READOUTS = (0.4, 0.6)
sha, read, dump = t.train.digest, t.job.read, t.train.dump


def audit(arm, seed):
    base = t.old.ROOT if arm == "Old50" else ROOT / arm
    meta = ROOT / "plans" / f"{seed}.json"
    specs = read(meta)
    assert specs["manifest"] == sha(t.old.MANIFEST)
    assert specs["sha256"] == sha(meta.with_suffix(".npy"))
    records = {}
    prev = None
    for stage in t.exp.STAGES:
        dest = base / "V" / seed if stage == "extension" else base / "B" / seed / stage
        row = read(dest / "result.json")
        cfg = read(dest / "config.json")
        assert (
            cfg == row["config"] and cfg["seed"] == int(seed) and cfg["stage"] == stage
        )
        expected = specs["stages"][stage]
        t.validate_config(cfg, expected["config"])
        if arm == "Old50":
            assert (
                row["files"]["final.pt"] == expected["model"]
                and cfg == expected["config"]
            )
        else:
            assert cfg["training_query"] == arm and cfg["score_csv_a"] == 0.4
            assert cfg["train_a"] == (0.6 if arm == "Fixed60" else "pair_midpoint")
            assert cfg["threshold_source"] == sha(t.__file__) and cfg[
                "plan_meta"
            ] == sha(meta)
            assert cfg["mid_source"] == sha(t.mid.__file__) and cfg[
                "roots_source"
            ] == sha(t.mid.roots.__file__)
        if prev:
            assert (
                cfg["parent"] == prev["files"]["final.pt"]
                and cfg["parent_state"] == prev["state"]
            )
        for name in ["final.pt", "val_scores.csv"] + (
            ["test_scores.csv"] if stage == "extension" else []
        ):
            assert sha(dest / name) == row["files"][name], dest / name
        ck = torch.load(dest / "final.pt", map_location="cpu", weights_only=True)
        assert ck["config"] == cfg
        net = t.exp.base.NoSV(cfg["arm"], int(seed), read(t.exp.base.moments.STATS))
        t.exp.attach(net, "B")
        if stage == "extension":
            t.exp.attach(net, "U")
        net.load_state_dict(ck["model"])
        assert t.job.rf.old.state_digest(net) == row["state"]
        records[stage] = dict(
            config=sha(dest / "config.json"),
            model=row["files"]["final.pt"],
            seconds=row["seconds"],
            runtime=row["runtime"],
            pairs=cfg["total_views"],
        )
        prev = row
    assert row["val_exact"] == 2053
    folder = ROOT / arm / "V" / seed
    receipt = read(folder / "verified.json")
    assert receipt == dict(
        curve=sha(folder / "curve.npz"), model=row["files"]["final.pt"]
    )
    return dict(stages=records, receipt=receipt, files=row["files"])


def scores(ds, arm, seed, frames, proof):
    base = t.old.ROOT if arm == "Old50" else ROOT / arm
    d, u = factor.read_scores(base / "V" / seed / f"{ds.split}_scores.csv", ds, frames)
    with np.load(ROOT / arm / "V" / seed / "curve.npz", allow_pickle=False) as data:
        assert str(data["model"]) == proof["receipt"]["model"] and int(
            data["seed"]
        ) == int(seed)
        np.testing.assert_array_equal(data["grid"], t.mid.scan.GRID)
        np.testing.assert_array_equal(data[ds.split + "_ids"], ds.ids)
        curve = data[ds.split][:, 2:].astype(float)
    assert np.all(np.isfinite(curve)) and (np.diff(curve, axis=1) < 0).all()
    np.testing.assert_array_equal(curve[:, t.mid.scan.ANCHOR], d)
    return {a: np.stack([curve[:, t.mid.scan.GRID.index(a)], u]) for a in READOUTS}


def masks(ds, dan, frames):
    masks = {"all": np.ones(len(ds.y), bool)}
    if not dan:
        durations = factor.length.duration_masks(ds, [frames[i] for i in ds.ids])
        masks.update({k: durations[k] for k in factor.length.CELLS})
        return masks
    masks["near"] = e.target.near_threshold(ds)
    rows = ds.rows
    i, j = np.concatenate(
        [
            v[np.array(np.triu_indices(len(v), 1))]
            for v in rows.groupby("player_id", sort=False).indices.values()
            if len(v) > 1
        ],
        axis=1,
    )
    loss = rows.loss.to_numpy(float)
    passed = loss <= np.log1p(-0.965)
    use = passed[i] != passed[j]
    core = (loss >= np.log1p(-0.97)) & (loss <= np.log1p(-0.96))
    masks["core"] = (core[i] & core[j])[use]
    assert not (masks["core"] & ~masks["near"]).any()
    return masks


def family_intervals(ds, family, values, pairs, draws=2000):
    """Sample families with replacement. Count a within-family pair once per copy."""
    if not pairs:
        return {}
    _, inv = np.unique(family, return_inverse=True)
    n = int(inv.max() + 1)
    idx = inv[ds.ia] * n + inv[ds.ib]
    rng = np.random.default_rng(20261221)
    counts = rng.multinomial(n, np.full(n, 1 / n), draws).astype(float)

    def sums(w):
        matrix = np.bincount(idx, weights=w, minlength=n * n).reshape(n, n)
        diag = np.diag(matrix).copy()
        np.fill_diagonal(matrix, 0)
        return ((counts @ matrix) * counts).sum(axis=1) + counts @ diag

    mass = sums(ds.weight)
    assert (mass > 0).all()
    result = {
        k: sums(ds.weight * values[k]) / mass
        for k in sorted({v for p in pairs for v in p})
    }
    return {
        f"{a}-{b}": np.quantile(result[a] - result[b], [0.025, 0.975]).tolist()
        for a, b in pairs
    }


def metrics(ds, family, pred, frozen):
    if frozen is None:
        assert ds.split == "val"
        fields, params, folds = e.budget.validate(ds, family, pred)
        return fields, dict(params=params, folds=folds)
    assert ds.split == "test" and set(pred) == set(frozen["params"])
    fields = {}
    for name, p in pred.items():
        diff = e.ev.oriented(ds, p)
        for k, v in e.budget.losses(diff, ds.y, frozen["params"][name]).items():
            fields[f"{name}.{k}"] = v
    return fields, None


def evaluate(ds, arms, frames, proof, dan, frozen):
    family = e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    groups = masks(ds, dan, frames)
    models = {
        a: {s: scores(ds, a, s, frames, proof[a][s]) for s in SEEDS} for a in arms
    }
    summary = dict(coverage=ds.coverage, readouts={})
    cross = {}
    for alpha in READOUTS:
        tag = str(alpha)
        part = summary["readouts"][tag] = dict(seeds={}, fits={}, stability={})
        ranking = {a: {s: models[a][s][alpha][0] for s in SEEDS} for a in arms}
        if not dan:
            part["consensus"] = factor.consensus(ds, ranking)
        for arm in arms:
            d = np.stack(list(ranking[arm].values()))
            signs = np.sign(d[:, ds.ib] - d[:, ds.ia])
            dis = [
                float(np.average(signs[i] != signs[j], weights=ds.weight))
                for i, j in combinations(range(3), 2)
            ]
            u = np.stack([models[arm][s][alpha][1] for s in SEEDS])
            part["stability"][arm] = dict(
                disagreement=dis,
                mean=float(np.mean(dis)),
                u_corr=np.corrcoef(u)[np.triu_indices(3, 1)].tolist(),
            )
        singles = {}
        for s in (*SEEDS, "ensemble"):
            pred = {
                a: (
                    np.mean([models[a][k][alpha] for k in SEEDS], axis=0)
                    if s == "ensemble"
                    else models[a][s][alpha]
                )
                for a in arms
            }
            if s == "ensemble":
                pred.update(
                    {
                        a + "d": np.stack([d, np.zeros_like(u)])
                        for a, (d, u) in pred.items()
                    }
                )
            params = frozen["readouts"][tag]["fits"][s] if frozen else None
            fields, fit = metrics(ds, family, pred, params)
            if fit:
                part["fits"][s] = fit
            values = {
                a + "." + k: fields[a + "." + k]
                for a in pred
                for k in (["sat", "acc"] if a in arms else ["sat"])
            }
            part["seeds"][s] = {
                g: {
                    k: float(np.average(v[m], weights=ds.weight[m]))
                    for k, v in values.items()
                }
                for g, m in groups.items()
                if g in ("all", "near", "core")
            }
            if s != "ensemble":
                for k, v in values.items():
                    if k not in singles:
                        singles[k] = np.zeros_like(v)
                    singles[k] += v / 3
        for agg, data in (("single", singles), ("ensemble", values)):
            pairs = [
                (a + "." + k, b + "." + k)
                for b, a in combinations(arms, 2)
                for k in ("sat", "acc")
            ]
            if agg == "ensemble":
                pairs += [(a + "d.sat", b + "d.sat") for b, a in combinations(arms, 2)]
                pairs += [(a + ".sat", a + "d.sat") for a in arms]
                cross.update(
                    {
                        tag + "." + k: v
                        for k, v in data.items()
                        if not k.endswith("d.sat")
                    }
                )
            part[agg] = {
                g: e.ev.paired(ds, family, m, data, pairs, 2000 if pairs else 0)
                for g, m in groups.items()
                if m.any()
            }
            if agg == "ensemble" and len(arms) > 1:
                part["family95"] = family_intervals(ds, family, data, pairs)
        print(
            ds.split,
            "dan" if dan else "full",
            tag,
            part["ensemble"]["all"]["metrics"],
            flush=True,
        )
    pairs = [(f"0.6.{a}.{k}", f"0.4.{a}.{k}") for a in arms for k in ("sat", "acc")]
    summary["cross_readout"] = e.ev.paired(
        ds, family, groups["all"], cross, pairs, 2000
    )
    return summary


def main(baseline, lock):
    os.umask(0o077)
    arms = t.ARMS[:1] if baseline else t.ARMS
    out = ROOT / ("baseline" if baseline else "evaluation")
    out.mkdir(parents=True, exist_ok=True)
    split = "test" if lock else "val"
    frozen = None
    if lock:
        path = out / "validation.json"
        if sha(path) != lock:
            raise ValueError("Wrong validation lock")
        frozen = read(path)
    proof = {a: {s: audit(a, s) for s in SEEDS} for a in arms}
    if frozen and (proof != frozen["proof"] or frozen["source"] != sha(__file__)):
        raise ValueError("Changed endpoints or evaluation code")
    result = dict(
        split=split, proof=proof, source=sha(__file__), validation=lock, modes={}
    )
    frames = e.p4.ChartCache().frames
    for mode, dan in e.budget.MODES.items():
        ds = e.p4.evaluation(split, dan=dan)
        record = evaluate(
            ds, arms, frames, proof, dan, frozen["modes"][mode] if frozen else None
        )
        result["modes"][mode] = record
        hist = read(e.OUT / ("heldout.json" if lock else "val_fit.json"))["modes"][mode]
        for agg in ("single", "ensemble"):
            ref = hist["metrics"][agg]["all"]["metrics"]
            got = record["readouts"]["0.4"][agg]["all"]["metrics"]
            for k in ("Old50.sat", "Old50.acc"):
                np.testing.assert_allclose(got[k], ref[k], atol=1e-10, rtol=0)
    path = out / ("heldout.json" if lock else "validation.json")
    dump(path, result)
    print(path, sha(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--test", metavar="VALIDATION_SHA256")
    args = p.parse_args()
    main(args.baseline, args.test)
