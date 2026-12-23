"""Rebuild V/0 continuations and check the transfer of the training-only filter."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_audit as audit, cnn_sv35_nocap_budget_train as budget  # noqa: E402
from scripts import cnn_sv35_nocap_budget_eval as scoring  # noqa: E402
from scripts.master_table_fixed180 import pairs, weights  # noqa: E402

sample, exp, data = budget.sample, budget.exp, audit.data
read, sha = audit.read, audit.sha
FOLDER = sample.ROOT / "eval" / "O_V_N_L_F_P"


def workload(plan, frames):
    # Frame counts use the same unshifted lengths as the grouping and replay decision.
    pending = charts = padded = replayed = 0
    for ids, *_ in plan:
        blocks = exp.train.groups(ids, frames, exp.job.rf.MAX_FRAMES)
        count = sum(len(g)*max(frames[i] for i in g) for g in blocks)
        charts += len(ids)
        padded += count
        if count > exp.job.rf.MAX_FRAMES*1.5:
            pending += 1
            replayed += count
    return dict(updates=len(plan), charts=charts, replay_updates=pending, reference_frames=padded,
                replay_reference_frames=replayed)


def verify(only_plan=False):
    ctx = list(audit.context(0))
    charts = data.chart_table()
    ctx[1] = {k: sorted(charts.index[charts.split == k]) for k in data.PARTS}
    frames = data.ChartCache().frames
    ref = read(sample.PLAN / "budget.json")
    if sample.reference()[1] != ref["charts"]:
        raise ValueError("Changed chart reference")
    report = {}
    for arm in sample.ARMS:
        net, cfg, plan = budget.build(ctx, arm)
        work = workload(plan, frames)
        print(arm, work, flush=True)
        report[arm] = dict(work=work, parent=cfg["initial"], draws=cfg["total_views"],
                           retained=cfg["retained"], digest=cfg["plan"])
        if only_plan:
            continue
        folder = sample.ROOT / arm / "0"
        if not exp.job.check(folder, cfg) or cfg != read(folder/"config.json"):
            raise ValueError(f"Incorrect endpoint {arm}")
        row = read(folder/"result.json")
        ck = torch.load(folder/"final.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model"])
        if (ck["config"] != cfg or exp.job.rf.old.state_digest(net) != row["state"]
                or row["link"] != net.link.tolist() or row["val_exact"] != len(ctx[1]["val"])
                or net.local.conv1.weight[:, 12:].count_nonzero()):
            raise ValueError(f"Mismatch reloading {arm}")
        report[arm].update(link=row["link"], seconds=row["seconds"], state=row["state"])
    if report["N"]["work"] != report["F"]["work"] or report["F"]["work"] != report["P"]["work"]:
        raise ValueError("Unequal filtering budgets")
    return report


def training():
    """Evaluate unaugmented scores with the learned head on every uncapped training pair."""
    rows = data.load_records("train")
    ids = sorted(rows.beatmap_id.unique())
    pos = {k: j for j, k in enumerate(ids)}
    values, report = {}, {}
    for arm in ("V", *sample.ARMS):
        folder = (exp.ROOT if arm == "V" else sample.ROOT) / arm / "0"
        d, u = audit.predictions(folder, ids, "train")
        values[arm] = d, u, read(folder/"result.json")["link"]
        report[arm] = dict(nll=0., acc=0., u_std=float(u.std()), d_range=float(np.ptp(d)))
    count = total = 0
    for _, part in rows.groupby(rows.player_id.factorize()[0]//1000):
        tab = pairs(part, pos)
        w = weights("record", tab["pn"], tab["n_players"])
        count += len(w)
        total += w.sum()
        for arm, (d, u, link) in values.items():
            metrics = audit.metrics("V", d, u, link, tab["ia"], tab["ib"], tab["y"], w)
            for k, v in metrics.items():
                report[arm][k] += v*w.sum()
    if count != data.manifest()["coverage"]["train"]["pairs"]:
        raise ValueError("Training records changed")
    for row in report.values():
        for k in ("nll", "acc"):
            row[k] = float(row[k]/total)
    return report


def transfer():
    """Diagnostic only. Freeze primary scores and calibration before constructing groups."""
    fit = read(FOLDER / "val_fit.json")
    test = read(FOLDER / "heldout.json")
    if test["val_sha256"] != sha(FOLDER / "val_fit.json"):
        raise ValueError("Calibration changed")
    ds = data.evaluation("test")
    frames = data.ChartCache().frames
    scores, files, baseline = scoring.load(ds, frames, test["arms"], exp.ROOT)
    if files != test["tests"]["new"]["full"]["files"]:
        raise ValueError("Changed test endpoint")
    losses = scoring.heldout(ds, scores, files, fit["modes"]["full"])
    # Same independent frozen A reference as in training. Test outcomes only used for reporting.
    source, hashes = audit.ev.load_scores(ds, frames, ["A"])
    ref = source["A"]["ensemble"][0]
    rows = ds.rows
    flag = sample.easy_flags(rows, pd.Series(ref, index=ds.ids))
    a, b = np.concatenate([ix[np.array(np.triu_indices(len(ix), 1))] for ix in
                           rows.groupby("player_id", sort=False).indices.values() if len(ix) > 1], axis=1)
    ids = rows.beatmap_id.map(ds.pos).to_numpy()
    np.testing.assert_array_equal(ids[a], ds.ia)
    np.testing.assert_array_equal(ids[b], ds.ib)
    easy = flag[a] & flag[b]
    near = np.abs(baseline[ds.ia] - baseline[ds.ib]) < 1
    masks = dict(both=easy, rest=~easy, both_near=easy & near, rest_near=~easy & near)
    used = {k: v for k, v in losses.items() if k.split(".")[0] in test["arms"] and not k.endswith(".bt")}
    fam = data.chart_table().loc[ds.ids, "beatmapset_id"].to_numpy()
    comparisons = [(f"{left}.{k}", f"{right}.{k}") for k in ("sat", "acc")
                   for left, right in (("F", "N"), ("F", "P"), ("P", "N"), ("L", "N"), ("N", "V"))]
    groups = {k: audit.ev.paired(ds, fam, m, used, comparisons, test["draws"]) for k, m in masks.items()}
    actual = test["tests"]["new"]["full"]["groups"]["all"]["metrics"]
    for k in used:
        subtotal = sum(groups[g]["share"]*groups[g]["metrics"][k] for g in ("both", "rest"))
        np.testing.assert_allclose(subtotal, actual[k], atol=1e-12, rtol=0.)
    return dict(reference=hashes, heldout_sha256=sha(FOLDER/"heldout.json"), groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans-only", action="store_true")
    args = parser.parse_args()
    report = verify(args.plans_only)
    if not args.plans_only:
        audit.ev.write(FOLDER / "audit.json", dict(endpoints=report, train=training(), transfer=transfer()))
