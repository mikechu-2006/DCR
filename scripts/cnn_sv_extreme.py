"""Compare native with/without SV models on content-defined P4 development subsets.

Never reads outcome labels for chart selection. Rebuild segment sizes and
weights before retaining 96.5% crossings. Fit a separate scale per seed,
model, metric and subset. Use --detail for the slower independent checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv_filter as base  # noqa: E402
from scripts import cnn_sv_m_train as m  # noqa: E402
from dcr.cnn_history_train import digest, dump  # noqa: E402

RUN = ROOT / "runs/cnn_p4"
OUT = RUN / "sv_extreme"
MODELS = ("early", "warm", "M")
COUNTS = ("users", "cs_users", "cs_support", "match7", "win7", "over965", "under965")


def features():
    f = pd.read_csv(
        RUN / "sv_filter/features.csv", float_precision="round_trip"
    ).set_index("beatmap_id", verify_integrity=True)
    for filename in ["reading", "behavior"]:
        table = pd.read_csv(
            OUT / f"{filename}.csv", float_precision="round_trip"
        ).set_index("beatmap_id", verify_integrity=True)
        assert set(f.index) == set(table.index)
        if "split" in table:
            assert table.pop("split").loc[f.index].equals(f.split)
        f = f.join(table)
    assert f.split.value_counts().to_dict() == {"train": 10993, "val": 2113}
    assert not f.isna().any().any()
    return f


def candidates(f):
    """Keep the exact same thresholds for training and validation charts."""
    b = f.big_active_rate
    e = f.exposure_4
    d = f.motion_dense
    support = f.cs_support >= 1
    out = {"none": np.zeros(len(f), bool)}
    for prefix, feature, limits in [
        ("active", b, [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]),
        ("pulses", f.sv_rate, [1, 2, 4, 5, 6, 8, 10]),
        ("repeat", e, [0.25, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]),
        ("motion", d, [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]),
        ("old", f.exposure_1s, [0.35]),
    ]:
        for limit in limits:
            out[f"{prefix}_{limit:g}"] = feature >= limit
    out["cs_only"] = support
    out["cs_2"] = f.cs_support >= 2
    out["cs_lift"] = f.cs_lift >= 0.02
    out["active_cs"] = (b >= 4) & support
    out["active_or_cs"] = (b >= 4) | ((b >= 2) & (f.cs_support >= 2))
    for suffix, test in {
        "repeat40": e >= 0.4,
        "repeat50": e >= 0.5,
        "repeat60": e >= 0.6,
        "repeat70": e >= 0.7,
        "repeat80": e >= 0.8,
        "motion10": d >= 0.1,
        "motion20": d >= 0.2,
        "motion30": d >= 0.3,
        "motion40": d >= 0.4,
        "motion50": d >= 0.5,
        "either": (e >= 0.5) | (d >= 0.4),
        "both": (e >= 0.5) & (d >= 0.2),
        "sustained": f.active_block_fraction >= 0.75,
        "very_fast": b >= 8,
    }.items():
        out[f"active_{suffix}"] = (b >= 4) & test
        out[f"hybrid_{suffix}"] = (b >= 4) & (test | support)
    return {k: np.asarray(v, dtype=bool) for k, v in out.items()}


def endpoint(folder, ids, seed):
    cfg = json.loads((folder / "config.json").read_text())
    res = json.loads((folder / "result.json").read_text())
    assert all(res[k] == v for k, v in cfg.items()) and cfg["seed"] == seed
    assert digest(folder / "val_scores.csv") == res["val_scores_sha256"]
    assert digest(folder / "final.pt") == res["checkpoint_sha256"]
    assert (
        m.torch.load(folder / "final.pt", weights_only=True, map_location="cpu")[
            "config"
        ]
        == cfg
    )
    table = pd.read_csv(
        folder / "val_scores.csv", float_precision="round_trip"
    ).set_index("beatmap_id", verify_integrity=True)
    assert set(ids) == set(table.index)
    return cfg, table.loc[ids], res


def verify_od(a, b):
    # The CUDA hosts may differ by one double-precision ULP while accumulating
    # the training mean. The model sees the entire table cast to float32.
    path = RUN / "input_od.csv"
    assert digest(path) == a["od_sha256"] == b["od_sha256"]
    raw = pd.read_csv(path, float_precision="round_trip").od.to_numpy()

    def normalized(cfg):
        scale = cfg["scaler"]
        return ((raw - scale["mean"]) / scale["std"]).astype(np.float32)

    np.testing.assert_array_equal(normalized(a), normalized(b))
    assert a["scaler"].keys() == b["scaler"].keys()
    for key in a["scaler"]:
        if key in ("mean", "std"):
            np.testing.assert_array_max_ulp(
                a["scaler"][key], b["scaler"][key], maxulp=1
            )
        else:
            assert a["scaler"][key] == b["scaler"][key]


def native_scores(model, seeds, f):
    vals = []
    for seed in seeds:
        if model == "early":
            root = RUN / "input_ablation" / str(seed)
            dirs = (root / "no_kiai", root / "no_scroll_kiai")
        else:
            dirs = tuple(root / str(seed) / "M" for root in (RUN / "rf15", m.OUTPUT))
            if model == "warm":
                dirs = tuple(p / "warm" for p in dirs)
        a, at, ar = endpoint(dirs[0], f.index, seed)
        b, bt, br = endpoint(dirs[1], f.index, seed)
        for t in (at, bt):
            np.testing.assert_array_equal(t.n_frames, f.n_frames)
        if model == "early":
            assert a["arm"] == "no_kiai" and b["arm"] == "no_scroll_kiai"
            skip = {"arm"}
        else:
            assert a["arm"] == b["arm"] == "M"
            assert b["ablation"] == "M_no_sv" and b["disabled_channels"] == [
                "sv",
                "sv_change",
            ]
            assert b["ablation_sha256"] == digest(m.__file__)
            assert b["scale"] == 0.4 and b["field"] == 1601 and b["raw_channels"] == 0
            skip = {
                "warm_sha256",
                "warm_loss",
                "ablation",
                "disabled_channels",
                "ablation_sha256",
            }
            if model == "M":
                for path, c in zip(dirs, (a, b)):
                    assert digest(path / "warm/final.pt") == c["warm_sha256"]
                assert a["warm_sha256"] != b["warm_sha256"]
        verify_od(a, b)
        skip.add("scaler")
        assert {k: v for k, v in a.items() if k not in skip} == {
            k: v for k, v in b.items() if k not in skip
        }
        assert ar["checkpoint_sha256"] != br["checkpoint_sha256"]
        vals.append((at.score.to_numpy(), bt.score.to_numpy()))
    return np.array(vals).transpose(1, 0, 2)


def changes(ds, scores):
    all_scores = scores.reshape(-1, scores.shape[-1])
    return all_scores[:, ds.ib] - all_scores[:, ds.ia]


def evaluate(ds, d, w, detail, families):
    scale = base.fit(d, ds.y, w)
    z = d * scale[:, None]
    loss = np.logaddexp(0, z) - ds.y * z
    acc = 0.5 + 0.5 * np.sign(d) * (2 * ds.y - 1)
    u = w / w.sum()
    n = len(scale) // 2
    change = loss[n:] - loss[:n]
    delta = change.mean(axis=0)
    results = dict(
        nll_with=float(loss[:n].mean(0) @ u),
        nll_without=float(loss[n:].mean(0) @ u),
        gap=float(delta @ u),
        by_seed=(change @ u).tolist(),
        beta=scale.tolist(),
        accuracy_delta=float((acc[n:] - acc[:n]).mean(0) @ u),
    )
    if detail:
        results.update(
            ci95=base.bootstrap(ds, w, {"delta": delta})["delta"],
            loo=base._loo(ds.ia, ds.ib, w, families, delta),
        )
    return results, delta


def verify(ds, keep, weights, score, summary):
    # Reconstruct directly from retained player records; avoid relying on old pair order.
    filtered = ds.rows[ds.rows.beatmap_id.isin(np.asarray(ds.ids)[keep])]
    subset = base.EvalSet(filtered, "val")
    for name, check, w in [
        ("full", subset, weights),
        ("dan", base.target_set(subset), weights[base.target_set(ds).mask]),
    ]:
        assert (w > 0).sum() == len(check.y)
        np.testing.assert_allclose(sorted(w[w > 0]), sorted(check.weight))
        for i, arm in enumerate(("with", "without")):
            nll = [
                check.evaluate(dict(zip(subset.ids, s[keep], strict=True)))["nll"]
                for s in score[i]
            ]
            np.testing.assert_allclose(
                np.mean(nll), summary[name]["nll_" + arm], atol=1e-8, rtol=0
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=range(3), default=[0, 1, 2]
    )
    parser.add_argument("--detail", nargs="+", default=[])
    args = parser.parse_args()
    seeds = args.seeds
    assert seeds == sorted(set(seeds))
    f = features()
    all_rules = candidates(f)
    if args.detail:
        all_rules = {
            key: all_rules[key] for key in dict.fromkeys(["none", *args.detail])
        }
    rows = base.development_rows(with_train=True)
    tr = f.split.to_numpy() == "train"
    vf = f[~tr]
    val = base.validation_set(rows)
    assert list(vf.index) == val.ids
    ti = base.segment_info(rows[rows.split == "train"], f[tr].index)
    vi, segments, dan, _ = base.comparisons(val, vf, {})
    families = (
        pd.read_csv(RUN / "val_features.csv", index_col="beatmap_id")
        .loc[val.ids]
        .beatmapset_id.to_numpy()
    )
    score = native_scores(args.model, seeds, vf)
    d = changes(dan, score)
    full_d = changes(val, score)
    table = []
    summary = {}
    original = None
    for rule, drop in all_rules.items():
        n, v = base.remaining(vi, ~drop[~tr])
        _, t = base.remaining(ti, ~drop[tr])
        w = base.reweight(val, (~drop[~tr], n), segments)
        assert v["pairs"] == (w > 0).sum() and abs(w.sum() - v["eligible"]) < 1e-6
        dw = w[dan.mask]
        v.update(dan_pairs=int((dw > 0).sum()), dan_weight=float(dw.sum()))
        info, delta = evaluate(dan, d, dw, bool(args.detail), families)
        if original is None:
            original = delta
        removed = dw == 0
        lost = dan.weight * removed
        info.update(
            dropped_mass=float(lost.sum() / dan.weight.sum()),
            contribution=float((original @ lost) / (original @ dan.weight)),
        )
        result = dict(train=t, val=v, dan=info)
        if args.detail:
            result["full"], _ = evaluate(val, full_d, w, True, families)
            verify(val, ~drop[~tr], w, score, result)
        summary[rule] = result
        table.append(
            dict(
                rule=rule,
                drop_train=int(drop[tr].sum()),
                drop_val=int(drop[~tr].sum()),
                drop_total=int(drop.sum()),
                train_pairs=t["pairs"],
                train_records=t["records"],
                val_pairs=v["pairs"],
                dan_pairs=v["dan_pairs"],
                gap=info["gap"],
                with_sv=info["nll_with"],
                without_sv=info["nll_without"],
                acc_delta=info["accuracy_delta"],
                capture=info["contribution"],
                **{key: int(f.loc[drop, key].sum()) for key in COUNTS},
            )
        )
    label = args.model + ("" if len(seeds) == 3 else "_" + "".join(map(str, seeds)))
    label += "_details" if args.detail else "_screen"
    frame = pd.DataFrame(table)
    frame.to_csv(OUT / f"{label}.csv", index=False)
    dump(
        OUT / f"{label}.json",
        dict(model=args.model, seeds=seeds, source=digest(__file__), rules=summary),
    )
    print(label, len(frame))
    print(
        frame[
            [
                "rule",
                "drop_total",
                "train_pairs",
                "dan_pairs",
                "gap",
                "capture",
                "over965",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
