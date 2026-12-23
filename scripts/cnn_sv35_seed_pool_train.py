"""Train-only score-space averaging, leave-one-seed-out and directional derivatives.

For seed i evaluate on its own complete training trajectory (equal weight per
optimizer update, including the S warm start) and the full record objective.
No calibration. t=0 is seed i, t=1 the three-way mean, t=1.5 the other two.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_seed_coverage import (  # noqa: E402
    Comparisons,
    ROOT,
    SEEDS,
    TrainingSet,
    digest,
    p4,
    plan_digest,
)
from scripts.cnn_sv35_seed_sampling import balanced_plan  # noqa: E402

OUT = ROOT / "pool_train"
ARMS = (
    "anneal",
    "baseline",
    "balanced",
    "fresh",
    "replay",
    "cold",
    "hot",
    "half",
    "double",
    "large",
    "scaled",
    "cosine",
    "delayed",
    "plateau",
    "linear",
)
EXTENDED = {"anneal", "cold", "hot", "fresh", "replay"}


def folder(seed, arm):
    if arm == "linear":
        return ROOT / arm / str(seed)
    group = (
        ""
        if arm in {"baseline", "replay", "fresh"}
        else "batch"
        if arm in {"balanced", "large", "scaled"}
        else "scheduler"
        if arm in {"cosine", "delayed", "plateau"}
        else "lr"
    )
    return ROOT / group / str(seed) / arm


def objective(plan, ids, accum=1):
    parts = []
    for step, (charts, i, j, y, w) in enumerate(plan):
        ix = np.searchsorted(ids, charts)
        if not np.array_equal(ids[ix], charts):
            raise ValueError("Missing training chart")
        size = min(accum, len(plan) - (step // accum) * accum)
        parts.append((ix[i], ix[j], y, w.astype(float) / size))
    return Comparisons(*(np.concatenate(x) for x in zip(*parts)))


def join(*parts):
    return Comparisons(
        *(
            np.concatenate([getattr(p, k) for p in parts])
            for k in ("a", "b", "y", "weight")
        )
    )


def load(rows, data, seed):
    info = p4.manifest()["plans"][str(seed)]
    start, end = info["warm"][0], info["end"][0]
    steps = end - start
    plan = p4.training_plan(seed, budget=600000)
    if plan_digest(plan[:end]) != info["sha256"]:
        raise ValueError("Bad original schedule")
    chunks = dict(
        none=[],
        orig=plan[start:end],
        extra=plan[end : end + steps],
        balanced=balanced_plan(rows, seed, steps),
    )
    head = objective(plan[:start], data.chart_ids)
    standard = objective(plan[:end], data.chart_ids)
    parts = dict(
        orig=standard,
        extra=join(standard, objective(chunks["extra"], data.chart_ids)),
        replay=join(standard, objective(chunks["orig"], data.chart_ids)),
        balanced=join(head, objective(chunks["balanced"], data.chart_ids)),
        accumulated=join(head, objective(chunks["orig"], data.chart_ids, 4)),
    )
    src = p4.RUN_DIR / "length" / str(seed)
    ends = {k: digest(src / k / "final.pt") for k in ("H60", "S/warm")}
    signatures = {k: plan_digest(v) for k, v in chunks.items()}
    out = {}
    for arm in ARMS:
        p = folder(seed, arm)
        row = json.loads((p / "result.json").read_text())
        cfg = row["config"]
        more = arm in EXTENDED or arm == "baseline"
        chunk = (
            "none"
            if arm == "baseline"
            else "balanced"
            if arm == "balanced"
            else "extra"
            if arm in EXTENDED and arm != "replay"
            else "orig"
        )
        pool = (
            "orig"
            if arm == "baseline"
            else "replay"
            if arm == "replay"
            else "accumulated"
            if arm in ("large", "scaled")
            else chunk
        )
        h = digest(p / "train_scores.csv")
        if (
            cfg["seed"] != seed
            or cfg["arm"] != arm
            or row["files"]["train_scores.csv"] != h
            or cfg.get("source", info["sha256"]) != info["sha256"]
            or cfg["sha"] != signatures[chunk]
            or cfg.get("checkpoint", cfg.get("warm"))
            != ends["H60" if more else "S/warm"]
            or cfg["steps"]
            != (len(chunks[chunk]) + cfg.get("accumulation", 1) - 1)
            // cfg.get("accumulation", 1)
            or cfg.get("additional", cfg.get("comparisons"))
            != sum(len(x[1]) for x in chunks[chunk])
        ):
            raise ValueError(f"Unmatched training export {p}")
        scores = (
            pd.read_csv(p / "train_scores.csv", float_precision="round_trip")
            .set_index("beatmap_id", verify_integrity=True)
            .score
        )
        np.testing.assert_array_equal(np.sort(scores.index), data.all_charts)
        assert np.isfinite(scores).all()
        out[arm] = (
            scores.loc[data.chart_ids].to_numpy(float),
            parts[pool],
            dict(score=h, schedule=info["sha256"], block=cfg["sha"], origin=pool),
        )
    return out


def compare(obj, d, mean, loo, center=None):
    single, g = obj.loss_gradient(d)
    avg, g_avg = center if center is not None else obj.loss_gradient(mean)
    other, g_other = obj.loss_gradient(loo)
    direction = mean - d
    s0, s1, s15 = (float(x @ direction) for x in (g, g_avg, g_other))
    if not (
        s0 <= avg - single + 1e-12
        and avg - single <= s1 + 1e-12
        and s1 <= 2 * (other - avg) + 1e-12
        and 2 * (other - avg) <= s15 + 1e-12
    ):
        raise ValueError("Nonconvex score segment")
    return dict(
        pairs=len(obj.y),
        mass=obj.weight.sum(),
        single=single,
        mean=avg,
        loo=other,
        gain=single - avg,
        gain_loo=single - other,
        add_back=other - avg,
        d_start=s0,
        d_mean=s1,
        d_loo=s15,
    )


def main():
    rows = p4.load_records("train")
    data = TrainingSet(rows)
    assert len(data.full.y) == p4.manifest()["coverage"]["train"]["pairs"]
    sources = [load(rows, data, s) for s in SEEDS]
    metrics = []
    OUT.mkdir(exist_ok=True, parents=True)
    for arm in ARMS:
        models = [source[arm] for source in sources]
        scores = np.stack([x[0] for x in models])
        mean = scores.mean(axis=0)
        center = data.full.loss_gradient(mean)
        for i, (d, sample, _) in enumerate(models):
            other = np.delete(scores, i, axis=0).mean(axis=0)
            for level, obj in (("train", data.full), ("own", sample)):
                metrics.append(
                    dict(
                        arm=arm,
                        level=level,
                        seed=i,
                        **compare(
                            obj, d, mean, other, center if level == "train" else None
                        ),
                    )
                )
        frame = pd.DataFrame(metrics)
        frame.to_csv(OUT / "details.csv", index=False)
        print(
            arm,
            frame[frame.arm == arm]
            .groupby("level")[["single", "mean", "loo", "gain", "d_start"]]
            .mean()
            .round(7)
            .to_string(),
            flush=True,
        )
    groups = frame.groupby(["arm", "level"], sort=False)
    summary = groups[
        ["single", "mean", "loo", "gain", "gain_loo", "add_back", "d_start"]
    ].mean()
    for col in ("gain", "gain_loo", "add_back"):
        summary[col + "_wins"] = groups[col].agg(lambda x: int((x > 0).sum()))
        summary[col + "_min"] = groups[col].min()
    summary.to_csv(OUT / "summary.csv")
    meta = dict(
        script=digest(__file__),
        beta=1,
        train=p4.manifest()["coverage"]["train"]["rows_sha256"],
        t=[0, 1, 1.5],
        inputs=[{k: v[2] for k, v in entry.items()} for entry in sources],
    )
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
