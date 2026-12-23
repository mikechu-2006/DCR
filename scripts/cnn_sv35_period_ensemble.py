"""Compare three-seed score averages on the original SV35 validation and test sets."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_period_eval as base, cnn_sv35_length as length, cnn_sv35_fusion as fusion

p4, root, read, digest = base.p4, base.ROOT, base.job.read, base.train.digest
ARMS = ("H60", "A", "B", "C")
PAIRS = [
    (a + suffix, b + suffix)
    for a, b in (*base.ARM_PAIRS, *[(a, "H60") for a in ARMS[1:]])
    for suffix in ("", "_acc")
]


def load(part):
    prior = read(root / ("validation.json" if part == "val" else "evaluation.json"))
    scores, files = {}, {}
    for arm in ARMS:
        columns = []
        for s in range(3):
            key = arm + str(s)
            if arm == "H60":
                folder = length.ROOT / str(s) / arm
                cfg = read(folder / "result.json")
                meta = read(folder / "test_meta.json")
                length.check_endpoint(arm, s, cfg, meta)
                path = folder / f"{part}_scores.csv"
                h = cfg["val_scores_sha256"] if part == "val" else meta["test_scores_sha256"]
                assert cfg["objective"] == "bt" and digest(folder / "final.pt") == cfg["checkpoint_sha256"]
            else:
                folder = base.export.folder(arm, s)
                info = prior["proof"][key]
                assert digest(folder / "final.pt") == info["checkpoint"]
                path = (
                    folder / "val_scores.csv"
                    if part == "val"
                    else root / "predictions" / arm / str(s) / "test_scores.csv"
                )
                h = info[part]
            assert digest(path) == h
            files[key] = h
            columns.append(base.read_score(path, part))
        scores[arm] = pd.concat(columns, axis=1).mean(axis=1, skipna=False)
    return pd.DataFrame(scores), files


def assess(scores, mode, locked=None):
    dan = mode == "dan"
    ds = p4.evaluation("val" if locked is None else "test", dan=dan)
    fam = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(base.cv.make_folds(ds, fam, "family")) if locked is None else None
    beta, fields = {}, {}
    for arm in ARMS:
        d = scores.loc[ds.ids, arm].to_numpy()
        x = d[ds.ib] - d[ds.ia]
        z, beta[arm] = base.logits(ds, x, folds, None if locked is None else locked[mode]["beta"][arm])
        fields[arm] = np.logaddexp(0.0, z) - ds.y * z
        fields[arm + "_acc"] = ((1 + np.sign(x)) / 2 == ds.y).astype(float)
        if locked is not None:
            check = ds.evaluate(scores[arm].to_dict(), beta=beta[arm])
            np.testing.assert_allclose(
                check["nll"], np.average(fields[arm], weights=ds.weight), atol=1e-12, rtol=0
            )
    masks = dict(all=np.ones(len(ds.y), bool))
    if dan:
        masks["near"] = base.target.near_threshold(ds)
    result = dict(beta=beta)
    for name, m in masks.items():
        result[name] = base.ev.paired(ds, fam, m, fields, PAIRS, 2000)
        print(ds.split, mode, name, result[name]["metrics"], flush=True)
    if locked is None:
        old = read(base.run.pool.ROOT / "validation.json")["joint"][mode]["models"]["A"]["score_avg_refit"]
        np.testing.assert_allclose(result["all"]["metrics"]["A"], old, atol=1e-11, rtol=0)
        if not dan:
            result["legacy_beta"] = fusion.fit(ds, [scores.loc[ds.ids, "H60"].to_numpy()])[0].item()
    elif not dan:
        legacy = ds.evaluate(scores["H60"].to_dict(), beta=locked["full"]["legacy_beta"])["nll"]
        result["legacy_nll"] = legacy
        np.testing.assert_allclose(legacy, result["all"]["metrics"]["H60"], atol=1e-8, rtol=0)
        previous = (
            pd.read_csv(p4.RUN_DIR / "window/ensemble/decomposition.csv")
            .query("arm=='H60' and split=='test' and group=='all'")
            .iloc[0]
        )
        np.testing.assert_allclose(
            [legacy, result["all"]["metrics"]["H60_acc"]],
            [previous.raw_mean, previous.ensemble_acc],
            atol=1e-9,
            rtol=0,
        )
    return result


def main():
    dest = root / "ensemble"
    dest.mkdir(exist_ok=True)
    for part in ("val", "test"):
        locked = read(dest / "val.json") if part == "test" else None
        scores, source = load(part)
        scores.to_csv(dest / f"{part}_scores.csv")
        report = dict(inputs=source, source=digest(__file__), protocol=p4.PROTOCOL)
        for mode in ("full", "dan"):
            report[mode] = assess(scores, mode, locked)
        base.train.dump(dest / f"{part}.json", report)


if __name__ == "__main__":
    main()
