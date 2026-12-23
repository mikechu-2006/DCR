"""Post-hoc decomposition of locked A995 NLL by frozen HA50 gap and duration."""

import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_ha50_link as ha, cnn_sv35_nohh_eval as experiment

ref, p4 = experiment.ref, ha.p4


def decompose(split, original, locked, frames):
    scores, proof = experiment.predictions("AN", locked if split == "test" else None)
    assert proof == original["proof"]
    ds = p4.evaluation(split)
    family = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(ref.cv.make_folds(ds, family, "family")) if split == "val" else None
    frozen, hashes = ha.load(ds, frames)
    d = frozen["ensemble"]
    diff = d[ds.ib] - d[ds.ia]
    gap = np.abs(diff)
    bins = dict(lt1=gap < 1, g1_3=(gap >= 1) & (gap < 3), g3_6=(gap >= 3) & (gap < 6), ge6=gap >= 6)
    durations = ha.study.duration_masks(ds, [frames[i] for i in ds.ids])
    if split == "val":
        assert bins["ge6"].sum() == 904
    losses, accuracy = {}, {}
    for arm in "AN":
        rows, correct = [], []
        for seed in range(3):
            key = arm + str(seed)
            x = scores[key].loc[ds.ids].to_numpy()
            beta = locked["full"]["beta"][key]
            z, scale = ref.logits(ds, x[ds.ib] - x[ds.ia], folds, beta if split == "test" else None)
            np.testing.assert_allclose(scale, beta, atol=1e-10, rtol=0)
            rows.append(np.logaddexp(0, z) - ds.y * z)
            correct.append((np.sign(z) + 1) * 0.5 == ds.y)
        losses[arm] = np.mean(rows, axis=0)
        accuracy[arm] = np.mean(correct, axis=0)
    result = dict(ha50=hashes)
    direction = diff * (ds.y - 0.5)
    result["ge6"] = {}
    for label, mask in [
        ("all", bins["ge6"]),
        ("reverse", bins["ge6"] & (direction < 0)),
        ("same", bins["ge6"] & (direction > 0)),
        ("tie", bins["ge6"] & (direction == 0)),
    ]:
        if mask.any():
            item = ref.ev.paired(ds, family, mask, losses, [], 0)
            item["accuracy"] = ref.ev.paired(ds, family, mask, accuracy, [], 0)["metrics"]
            item["contribution"] = (item["metrics"]["N"] - item["metrics"]["A"]) * item["share"]
            result["ge6"][label] = item
            print(split, "ge6", label, item, flush=True)
    if split == "val":
        assert result["ge6"]["reverse"]["pairs"] == 107
    for name, masks in [("gap", bins), ("duration", {k: durations[k] for k in ha.study.CELLS})]:
        np.testing.assert_array_equal(sum(masks.values()), np.ones_like(gap))
        data = result[name] = {}
        for label, mask in masks.items():
            item = data[label] = ref.ev.paired(ds, family, mask, losses, [], 0)
            delta = item["metrics"]["N"] - item["metrics"]["A"]
            item.update(delta=delta, contribution=delta * item["share"])
            print(split, label, item, flush=True)
        for arm in "AN":
            total = sum(v["share"] * v["metrics"][arm] for v in data.values())
            np.testing.assert_allclose(total, original["full"]["all"]["metrics"][arm], atol=1e-11, rtol=0)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    test = experiment.ROOT / "evaluation.json"
    locked, held = map(experiment.job.read, (experiment.VAL, test))
    assert held["validation"] == experiment.train.digest(experiment.VAL)
    cache_frames = p4.ChartCache().frames
    experiment.train.dump(
        experiment.ROOT / "slices.json",
        dict(
            evaluation=experiment.train.digest(test),
            validation=held["validation"],
            source=experiment.train.digest(__file__),
            val=decompose("val", locked, locked, cache_frames),
            test=decompose("test", held, locked, cache_frames),
        ),
    )
