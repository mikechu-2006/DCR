"""Screen content-only SV exclusions on P4 development data and export a reversible subset."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import development_rows, validation_set, EvalSet  # noqa: E402
from dcr.cnn_dan_eval import target_set  # noqa: E402
from scripts import cnn_sv_filter_replay as replay  # noqa: E402
from scripts.cnn_length_sv_validation import bootstrap, _loo  # noqa: E402

OUT, digest = replay.OUT, replay.digest
SEEDS = range(3)
TESTS = ("ablation04", "h60", "ablation02", "ablation01")
ALTS = {
    "pulses": [100, 200, 500],
    "sv_rate": [1, 2, 3, 4, 5],
    "big_active_rate": [0.5, 1, 1.5, 2, 2.5, 3, 4],
    "big_active": [100, 200, 300, 500],
    "exposure_1s": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
    "exposure_4": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    "active_seconds_with_change": [20, 40, 60, 100],
}


def candidates(f):
    out = {"none": np.zeros(len(f), bool)}
    for key, levels in ALTS.items():
        for limit in levels:
            out[f"{key}_{limit:g}"] = f[key].to_numpy() >= limit
    out["exposed_or_burst"] = out["exposure_1s_0.3"] | out["exposure_4_0.2"]
    out["exposed_or_dense"] = out["exposure_1s_0.3"] | out["big_active_rate_2"]
    return out


def scores(val, f):
    meta = json.loads((OUT / "replay.json").read_text())
    assert meta["source"] == digest(replay.__file__) and meta["inputs"] == digest(
        OUT / "replay_inputs.json"
    )
    assert meta["output"] == digest(OUT / "replay.csv")
    frame = pd.read_csv(OUT / "replay.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    assert sorted(frame.index) == val.ids
    frame = frame.loc[val.ids]
    audit = {}
    for seed in SEEDS:
        for arm in replay.ARMS:
            pt = replay.checkpoint(arm, seed)
            orig = pd.read_csv(
                pt.with_name("val_scores.csv"), float_precision="round_trip"
            ).set_index("beatmap_id")
            orig = orig.loc[val.ids]
            assert np.array_equal(orig.n_frames, f.n_frames)
            key = f"{arm}_{seed}"
            diff = np.abs(orig.score - frame[key if arm == "H60" else "orig_" + key])
            audit[key] = [float(diff.mean()), float(diff.max())]
            if arm != "H60":
                frame["v1_" + key] = orig.score
                frame["v2_" + key] = orig.score_p02
            else:
                flat = (f.sv_range == 0) & (f.pulses <= 1)
                np.testing.assert_array_equal(
                    frame.loc[flat, key], frame.loc[flat, "flat_" + key]
                )

    def columns(prefix):
        return frame[[prefix + "_" + str(i) for i in SEEDS]].to_numpy().T.copy()

    pairs = {
        k: (columns(prefix + "no_kiai"), columns(prefix + "no_scroll_kiai"))
        for k, prefix in (
            ("ablation01", "v1_"),
            ("ablation02", "v2_"),
            ("ablation04", ""),
        )
    }
    pairs["h60"] = (columns("H60"), columns("flat_H60"))
    return pairs, audit


def segment_info(rows, index):
    pos = index.get_indexer(rows.beatmap_id)
    codes, players = pd.factorize(rows.player_id, sort=False)
    assert pos.min() >= 0
    return pos, codes, len(players)


def remaining(info, keep):
    pos, codes, count = info
    n = np.bincount(codes[keep[pos]], minlength=count)
    return n, dict(
        charts=int(keep.sum()),
        records=int(n.sum()),
        eligible=int(n[n >= 2].sum()),
        segments=int((n >= 2).sum()),
        pairs=int((n * (n - 1) // 2).sum()),
    )


def reweight(ds, masks, segments):
    keep, n = masks
    valid = keep[ds.ia] & keep[ds.ib]
    pn = n[segments[valid]]
    if not np.all(pn >= 2):
        raise ValueError("Invalid comparison after removal")
    w = np.zeros(len(ds.y))
    w[valid] = 2 / (pn - 1)
    return w


def comparisons(ds, features, score):
    # Preserve the original row order. Recompute n within each player segment after the cut.
    parts = segment_info(ds.rows, features.index)
    sizes = np.bincount(parts[1])
    segment = np.repeat(np.arange(len(sizes)), sizes * (sizes - 1) // 2)
    assert len(segment) == len(ds.y)
    old = reweight(ds, (np.ones(len(features), bool), sizes), segment)
    np.testing.assert_allclose(old, ds.weight, atol=1e-14)
    dan = target_set(ds)
    differences = {
        name: np.concatenate([v[:, ds.ib] - v[:, ds.ia] for v in s])
        for name, s in score.items()
    }
    return parts, segment, dan, differences


def fit(d, y, w):
    # Independent positive temperature for each seed. Share it with H60 flat intervention only.
    b = np.ones(len(d))
    for _ in range(35):
        p = expit(b[:, None] * d)
        grad = ((p - y) * d) @ w
        hess = (p * (1 - p) * d * d) @ w
        step = np.clip(grad / np.maximum(1e-12, hess), -b, 0.75 * b)
        b = np.clip(b - step, 1e-6, 1000)
        if max(abs(grad)) / w.sum() < 1e-10:
            break
    if max(abs((expit(b[:, None] * d) - y) * d @ w)) / w.sum() > 1e-7:
        raise ValueError("Temperature did not converge")
    return b


def paired(d, y, w, same):
    b = fit(d[:3] if same else d, y, w)
    if same:
        b = np.tile(b, 2)
    z = d * b[:, None]
    loss = np.logaddexp(0, z) - y * z
    return loss[3:] - loss[:3], loss, b


def check_rule(ds, val_rows, features, keep, w, mask, dan, all_loss):
    # Cross-check vectorised weights by independently rebuilding the pair table and re-scoring.
    # Removing the first chart of an interleaved player segment can change
    # groupby(sort=False) order. Retain the parent order for a pairwise check.
    ordered = val_rows.assign(order=pd.factorize(val_rows.player_id, sort=False)[0])
    filtered = ordered.loc[ordered.beatmap_id.isin(features.index[keep])]
    sub = EvalSet(filtered.sort_values("order", kind="stable"), "val")
    np.testing.assert_allclose(w[w > 0], sub.weight)
    for attr in ("ia", "ib"):
        before = np.asarray(ds.ids)[getattr(ds, attr)[w > 0]]
        after = np.asarray(sub.ids)[getattr(sub, attr)]
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(ds.y[w > 0], sub.y)
    np.testing.assert_array_equal(mask[w > 0], target_set(sub).mask)
    assert len(dan.y) == mask.sum()
    for mode in ("dan", "full"):
        part = target_set(sub) if mode == "dan" else sub
        for name, (x, z) in all_loss["scores"].items():
            values = []
            for i in SEEDS:
                beta = all_loss[mode][name]["beta"][i]
                scores = dict(zip(sub.ids, x[i, keep], strict=True))
                first = part.evaluate(scores)
                # The standard full-val solver stops at ~1e-6 in beta. Compare
                # the held-fixed H60 replay at the same beta as the Newton fit.
                np.testing.assert_allclose(first["beta"], beta, atol=3e-6, rtol=1e-6)
                if name == "h60":
                    first = part.evaluate(scores, beta=beta)
                second = part.evaluate(
                    dict(zip(sub.ids, z[i, keep], strict=True)),
                    beta=first["beta"] if name == "h60" else None,
                )
                values.append(second["nll"] - first["nll"])
            np.testing.assert_allclose(
                values, all_loss[mode][name]["seeds"], rtol=0, atol=1e-8
            )


def describe(ds, w, differences, families, detail):
    out = {}
    deltas = {}
    wt = w / w.sum()
    for name in TESTS if detail else TESTS[:2]:
        d = differences[name]
        change, loss, beta = paired(d, ds.y, w, name == "h60")
        delta = change.mean(0)
        row = out[name] = dict(
            mean=float(delta @ wt),
            seeds=(change @ wt).tolist(),
            baseline=float(loss[:3].mean(0) @ wt),
            beta=beta.tolist(),
        )
        if detail:
            deltas[name] = delta
            row["leave_one_set"] = _loo(ds.ia, ds.ib, w, families, delta)
            acc = (0.5 + 0.5 * np.sign(d) * (2 * ds.y - 1)) @ wt
            row["accuracy_change"] = float(acc[3:].mean() - acc[:3].mean())
    if detail:
        for key, ci in bootstrap(ds, w, deltas).items():
            out[key]["ci95"] = ci
    return out


def run(args):
    rows = development_rows(with_train=True)
    val = validation_set(rows)
    f = pd.read_csv(OUT / "features.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    train = f[f.split == "train"]
    vf = f[f.split == "val"]
    assert list(vf.index) == val.ids
    tr = rows[rows.split == "train"]
    assert set(train.index) == set(tr.beatmap_id)
    ti = segment_info(tr, train.index)
    families = (
        pd.read_csv(OUT.parent / "val_features.csv")
        .set_index("beatmap_id")
        .loc[val.ids]
        .beatmapset_id.to_numpy()
    )
    score, audit = scores(val, vf)
    print("validation replay MAE/max", audit, flush=True)
    vi, seg, dan, diffs = comparisons(val, vf, score)
    dd = {k: v[:, dan.mask].copy() for k, v in diffs.items()}
    tr_masks = candidates(train)
    if args.rules and not set(args.rules) <= set(tr_masks):
        raise ValueError(f"Unknown exclusions: {set(args.rules)-set(tr_masks)}")
    results = {}
    detail = bool(args.rules)
    for name, drop in candidates(vf).items():
        if detail and name not in ("none", *args.rules):
            continue
        n, va = remaining(vi, ~drop)
        _, ta = remaining(ti, ~tr_masks[name])
        w = reweight(val, (~drop, n), seg)
        assert (
            va["pairs"] == np.count_nonzero(w) and abs(w.sum() - va["eligible"]) < 1e-6
        )
        wd = w[dan.mask]
        va.update(dan_pairs=int(np.count_nonzero(wd)), dan_weight=float(wd.sum()))
        result = results[name] = dict(
            train=ta, val=va, dan=describe(dan, wd, dd, families, detail)
        )
        if detail:
            result["full"] = describe(val, w, diffs, families, True)
            check_rule(
                val, val.rows, vf, ~drop, w, dan.mask, dan, dict(result, scores=score)
            )
        print(
            f"{name:31}",
            len(train) - ta["charts"],
            len(vf) - va["charts"],
            ta["pairs"],
            va["dan_pairs"],
            *(f"{v['mean']:+.6f}" for v in result["dan"].values()),
            flush=True,
        )
    payload = dict(
        source=digest(__file__),
        features=digest(OUT / "features.csv"),
        replay=digest(OUT / "replay.csv"),
        split="dev",
        q=0.965,
        replay_error=audit,
        results=results,
    )
    replay.rf.train.dump(
        OUT / ("evaluation.json" if detail else "screen.json"), payload
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", nargs="+")
    run(parser.parse_args())
