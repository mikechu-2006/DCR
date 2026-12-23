"""SV35 validation only. 3 independent warm CNNs vs a single two-stage CNN.

For each family-pair holdout, fit one slope per member on remaining families.
Average the calibrated warm logits before computing NLL. The single-model
reference averages losses AFTER scoring separate joint checkpoints.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_lr_summary as ctrl  # noqa: E402

budget, study, base = ctrl.budget, ctrl.study, ctrl.job.base
ROOT = study.ROOT
OUT = ctrl.job.ROOT / "split_cnn"
ARMS = ("M", "L", "XL")


def read(path):
    return json.loads(path.read_text())


def endpoint(cv, arm, seed, stats, prior=None):
    warm = prior is None
    stage = "warm" if warm else "joint"
    path = ROOT / str(seed) / arm / ("warm" if warm else "")
    cfg = read(path / "config.json")
    plan = study.p4.manifest()["plans"][str(seed)]
    steps, views = plan["warm" if warm else "end"]
    model = base.NoSV(arm, seed, stats)
    expected = dict(
        seed=seed,
        arm=arm,
        stage=stage,
        steps=steps,
        views=views,
        budget=100000 if warm else 300000,
        protocol=study.p4.PROTOCOL,
        stats_sha256=ctrl.digest(ROOT / "stats.json"),
        schedule_sha256=plan["sha256"],
        field=model.field,
        parameters=503490,
        sv=False,
        od_input="head",
        active_cnn_channels=12,
        active_raw_channels=0,
        attn_init_sha256=None,
        power=2,
        scale=0.4,
        objective="bt",
        init_sha256=base.rf.old.state_digest(model.local),
    )
    if prior:
        expected.update(warm_sha256=prior["checkpoint"], warm_od_slope=prior["od"])
    if (
        not expected.items() <= cfg.items()
        or model.attention is not None
        or sum(p.numel() for p in model.parameters()) != 503490
    ):
        raise ValueError(f"Unexpected structure or budget at {path}")
    for name, sha in cfg["sources"].items():
        if ctrl.digest(study.p4.ROOT / name) != sha:
            raise ValueError(f"Source mismatch {name}")
    state, row = base.rf.load_checkpoint(path, cfg)
    model.load_state_dict(state, strict=True)
    if model.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Suppressed CNN channels in use")
    first, last = row["probes"][0], row["probes"][-1]
    if (
        [first["step"], first["views"]] != ([0, 0] if warm else plan["warm"])
        or [last["step"], last["views"]] != [steps, views]
        or prior
        and abs(first["loss"] - prior["probe"]) > 1.0e-6
    ):
        raise ValueError("Invalid stage boundary")
    raw = cv.read_scores(path / "val_scores.csv")
    result = cv.val.evaluate(dict(zip(cv.val.ids, raw, strict=True)))
    for k, v in result.items():
        np.testing.assert_allclose(v, row["validation"][k], rtol=0, atol=1e-9)
    return raw, dict(
        seed=seed,
        arm=arm,
        stage=stage,
        views=views,
        steps=steps,
        field=model.field,
        dilations=list(model.dilations),
        parameters=cfg["parameters"],
        od=model.od_slope.item(),
        probe=last["loss"],
        checkpoint=row["checkpoint_sha256"],
        val_sha256=row["val_scores_sha256"],
        schedule=cfg["schedule_sha256"],
    )


def compare(cv, arm):
    ds = cv.val
    warm, joint, sources = [], [], []
    for s in ctrl.SEEDS:
        a, first = endpoint(cv, arm, s, read(ROOT / "stats.json"))
        b, last = endpoint(cv, arm, s, read(ROOT / "stats.json"), first)
        if first["dilations"] != last["dilations"] or first["field"] != last["field"]:
            raise ValueError("CNN geometry mismatch")
        sources.extend([first, last])
        warm.append(a)
        joint.append(b)
    w, _ = budget.val_row(cv, np.stack(warm))
    j, _ = budget.val_row(cv, np.stack(joint))
    for source in sources:
        results = w if source["stage"] == "warm" else j
        source["nll"] = budget.avg(results[f"oof_{source['seed']}"], ds.weight)
    values = {
        "split": w["oof_mean"],
        "single": j["oof"],
        **{f"single{s}": j[f"oof_{s}"] for s in ctrl.SEEDS},
    }
    comparisons = [("split", k) for k in values if k != "split"]
    ci = study.account_intervals(
        ds.account, ds.weight, values, comparisons, study.DRAWS
    )
    leave = study.leave_family(
        cv.family[ds.ia], cv.family[ds.ib], ds.weight, values, comparisons
    )
    contrasts = []
    for x, y in comparisons:
        key = x + "-" + y
        lo, hi = ci[key]
        contrasts.append(
            dict(
                arm=arm,
                reference=y,
                split=budget.avg(values[x], ds.weight),
                single=budget.avg(values[y], ds.weight),
                delta=budget.avg(values[x] - values[y], ds.weight),
                account_lo=lo,
                account_hi=hi,
                **leave[key],
            )
        )
    row = dict(
        **contrasts[0],
        field=sources[0]["field"],
        parameters=sources[0]["parameters"],
        split_pairs=sum(s["views"] for s in sources[::2]),
        split_steps=sum(s["steps"] for s in sources[::2]),
        warm_avg_single=budget.avg(w["oof"], ds.weight),
        refit=budget.avg(w["score_avg_refit"], ds.weight),
        **{f"seed{s}": contrasts[s + 1]["single"] for s in ctrl.SEEDS},
        **{f"seed{s}_pairs": sources[2 * s + 1]["views"] for s in ctrl.SEEDS},
        **{f"seed{s}_steps": sources[2 * s + 1]["steps"] for s in ctrl.SEEDS},
    )
    return row, contrasts, sources


def main():
    cv = ctrl.CalibrationCV()
    if cv.val.split != "val" or len(cv.val.y) != 117450:
        raise ValueError("Expected complete SV35 validation set")
    summary, comparisons, sources = [], [], []
    for arm in ARMS:
        row, d, f = compare(cv, arm)
        summary.append(row)
        comparisons.extend(d)
        sources.extend(f)
        print(arm, row, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "contrasts.csv", index=False)
    pd.DataFrame(sources).to_csv(OUT / "seeds.csv", index=False)
    meta = dict(
        inputs=sources,
        protocol=study.p4.PROTOCOL,
        split="val",
        pairs=len(cv.val.y),
        account_draws=study.DRAWS,
        fold_seed=cv.fold_seed,
        script=ctrl.digest(__file__),
        schedule_note="3 independent warm runs vs 1 warm plus joint continuation, LR and optimizer reset at stage change.",
    )
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
