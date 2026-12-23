"""Factor50 validation for equal-weight ensembles of raw d and log-scale u."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_eval as ev

SEEDS = (0, 1, 2)


def ensemble(entries, ds, frames):
    if set(entries) != set(SEEDS):
        raise ValueError("Expected exactly seeds 0, 1 and 2")
    scores = [ev.read_scores(entries[s], ds, frames) for s in SEEDS]
    return np.mean(np.stack(scores), axis=0, dtype=np.float64)


def evaluate(mode, frames, files, ref, out, sources):
    ds = ev.p4.evaluation("val", dan=mode == "dan")
    family = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(ev.link.cv.make_folds(ds, family, "family"))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([f[2] for f in folds])), np.arange(len(ds.y))
    )
    masks = {"all": np.ones(len(ds.y), dtype=bool)}
    if mode == "dan":
        masks["near"] = ev.link.target.near_threshold(ds)
    else:
        lengths = ev.length.duration_masks(ds, np.array([frames[i] for i in ds.ids]))
        masks.update({k: lengths[k] for k in ev.length.CELLS})
        ha, _ = ev.ha.load(ds, frames)
        gaps = abs(ha["ensemble"][ds.ib] - ha["ensemble"][ds.ia])
        for lo, hi in zip(ev.GAPS, ev.GAPS[1:]):
            masks[f"gap_{lo}_{hi}"] = (gaps >= lo) & (gaps < hi)

    ranking, values = {}, {}
    result = dict(calibration={}, groups={})
    for name, entries in files.items():
        d, u = ensemble(entries, ds, frames)
        ranking[name] = {"ensemble": d}
        key = [ref["proof"][f"{name}.{s}"]["val"] for s in SEEDS]
        path = out / "ensemble_cache" / f"{name}.{mode}.json"
        losses, fits = ev.cached_fit(ds, folds, (d, u), path, sources, key)
        result["calibration"][name] = fits
        for k, v in losses.items():
            values[f"{name}.{k}"] = {"ensemble": v}
        print(
            mode,
            name,
            *(f"{np.average(v, weights=ds.weight):.8f}" for v in losses.values()),
            flush=True,
        )

    if mode == "full":
        vote = ev.consensus(ds, ranking)
        expected = ref[mode]["consensus10"]
        assert vote["pairs"] == expected["pairs"]
        rates = {n: v["ensemble"] for n, v in vote["models"].items()}
        assert rates == {n: v["ensemble"] for n, v in expected["models"].items()}
        result["consensus10"] = dict(pairs=vote["pairs"], accuracy=rates)
    for group, mask in masks.items():
        if not mask.any():
            continue
        stats = ev.paired(
            ds, family, mask, values, ev.length.DRAWS if group in ("all", "near") else 0
        )
        del stats["by_seed"]
        for contrast in stats.get("contrasts", {}).values():
            del contrast["deltas"]
        base = ref[mode]["groups"][group]
        assert stats["pairs"] == base["pairs"]
        stats["ensemble_minus_single_mean"] = {
            k: v - base["metrics"][k] for k, v in stats["metrics"].items()
        }
        result["groups"][group] = stats
    return result


def main(replica):
    os.umask(0o077)
    out = ev.ROOT / "replica84" if replica else ev.ROOT
    old = out / ("validation.all84.json" if replica else "validation.json")
    ref = ev.job.read(old)
    assert ref["split"] == "val" and ref["seeds"] == list(SEEDS)
    files, proof, missing = ev.endpoints(SEEDS, False)
    assert not missing and len(proof) == 36
    for name, entries in files.items():
        for s in SEEDS:
            key = f"{name}.{s}"
            row = ref["proof"][key]
            if replica and s == 2:
                entries[s] = out / entries[s].relative_to(ev.ROOT)
                assert row["schedule"] == proof[key]["schedule"]
            else:
                assert row == proof[key]
            assert ev.train.digest(entries[s]) == row["val"]
            assert (
                ev.train.digest(entries[s].with_name("final.pt")) == row["checkpoint"]
            )
    sources = {
        Path(p).name: ev.train.digest(p)
        for p in (
            __file__,
            ev.__file__,
            ev.link.__file__,
            ev.link.cv.__file__,
            ev.link.po.__file__,
            ev.link.target.__file__,
            ev.p4.__file__,
            ev.p4.SPLIT_INFO,
            ev.ha.__file__,
            ev.length.__file__,
        )
    }
    result = dict(
        protocol=ev.p4.PROTOCOL,
        split="val",
        seeds=SEEDS,
        aggregation="mean d and mean u before calibration",
        reference=ev.train.digest(old),
        sources=sources,
        fold_seed=ev.link.cv.SEED,
        replica84=replica,
        bootstrap=dict(
            unit="account",
            draws=ev.length.DRAWS,
            seed=ev.length.RNG_SEED,
            fixed="fold predictions",
        ),
        calibration_fields=["beta", "epsilon", "rho"],
    )
    frames = ev.p4.ChartCache().frames
    for mode in ("full", "dan"):
        result[mode] = evaluate(mode, frames, files, ref, out, sources)
    path = out / "validation.ensemble.json"
    ev.train.dump(path, result)
    print(path, ev.train.digest(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replica84",
        action="store_true",
        help="Replace seed 2 only for the all-A4500 check",
    )
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    with threadpool_limits(1):
        main(parser.parse_args().replica84)
