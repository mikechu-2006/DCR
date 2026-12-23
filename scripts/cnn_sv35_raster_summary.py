"""Audit and compare completed S/H60 raster runs on SV35 validation only.

python -B scripts/cnn_sv35_raster_summary.py [--stage joint] [--json]

Each code is jitter / soft / mirror. Scores are calibrated out of fold by
beatmap set. Deltas average per-model losses over the common seeds, keeping
those models and their calibration fixed when resampling accounts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_calibration import CalibrationCV, N_FOLDS, _sha, p4, study  # noqa: E402

ROOT = p4.RUN_DIR / "raster"
STAGES = ("warm", "joint")
FACTORS = ("jitter", "soft", "mirror")


def endpoint(cv, folder, stage, code, seed):
    """Verify both files before loading weights or using any predictions."""
    import torch
    from scripts.cnn_sv35_train import NoSV, rf

    row = json.loads((folder / "result.json").read_text())
    cfg = row["config"]
    expected = dict(protocol=p4.PROTOCOL, code=code, seed=seed, stage=stage)
    if (not expected.items() <= cfg.items()
            or not re.fullmatch(r"[0-9a-f]{64}", cfg["plan"])):
        raise ValueError(f"Wrong run identity or sample plan at {folder}")
    for name in ("final.pt", "val_scores.csv"):
        if row["files"].get(name) != _sha(folder / name):
            raise ValueError(f"Bad {name} digest at {folder}")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    # MirrorNoSV shares the exact parameter layout. Only the state is checked,
    # so no raw charts or model inference are required here.
    net = NoSV("S" if stage == "warm" else "H60", seed,
               dict(mean=[0.] * 20, std=[1.] * 20))
    net.load_state_dict(ck["model"])
    if (ck["config"] != cfg or rf.old.state_digest(net) != row["state"]
            or net.od_slope.item() != row["od_slope"]
            or net.local.conv1.weight[:, 12:].count_nonzero()):
        raise ValueError(f"Bad checkpoint configuration or state at {folder}")
    scores = cv.read_scores(folder / "val_scores.csv")
    table = dict(zip(cv.val.ids, scores, strict=True))
    for name, beta in (("val", None), ("unscaled", 1.)):
        measured = cv.val.evaluate(table, beta=beta)
        for key, value in measured.items():
            if not np.isclose(value, row[name][key], atol=1e-9, rtol=1e-9):
                raise ValueError(f"Wrong {name}/{key} metric at {folder}")
    return cfg["plan"], cv.crossfit(scores, by="family", include_length=False)["global_loss"]


def comparisons(cv, losses):
    """Compare each active bit to its matched off cell, plus every cell to 000."""
    ds = cv.val
    deltas = {}
    rows = []
    for code in sorted(losses):
        refs = {code[:i] + "0" + code[i + 1:]: FACTORS[i]
                for i, bit in enumerate(code) if bit == "1"}
        if code != "000":
            refs.setdefault("000", "combined")
        for other, effect in sorted(refs.items()):
            seeds = sorted(losses[code].keys() & losses.get(other, {}).keys())
            if not seeds:
                continue
            label = f"{code}-{other}"
            diff = np.stack([losses[code][s] - losses[other][s] for s in seeds])
            values = np.average(diff, weights=ds.weight, axis=1)
            deltas[label] = diff.mean(axis=0)
            rows.append(dict(contrast=label, factor=effect, delta=float(values.mean()),
                             by_seed=dict(zip(seeds, values.tolist(), strict=True))))
    if not rows:
        return rows
    pairs = [(name, "zero") for name in deltas]
    deltas["zero"] = np.zeros_like(ds.weight)
    ci = study.account_intervals(ds.account, ds.weight, deltas, pairs, study.DRAWS)
    loo = study.leave_family(cv.family[ds.ia], cv.family[ds.ib], ds.weight, deltas, pairs)
    for row in rows:
        key = row["contrast"] + "-zero"
        row.update(account95=ci[key], leave_family=loo[key])
    return rows


def summarize(root=ROOT, stages=STAGES):
    """An atomically published result.json marks the end of each stage."""
    cv = None
    report = dict(protocol=p4.PROTOCOL, folds=N_FOLDS, draws=study.DRAWS,
                  pairs=p4.manifest()["coverage"]["val"]["pairs"], stages={})
    for stage in stages:
        if stage not in STAGES:
            raise ValueError(f"Unknown stage {stage}")
        losses, plans = {}, {}
        for item in sorted(Path(root).glob(f"[01][01][01]/*/{stage}/result.json")):
            folder = item.parent
            code, seed = folder.parent.parent.name, int(folder.parent.name)
            if cv is None:
                cv = CalibrationCV()
            plan, loss = endpoint(cv, folder, stage, code, seed)
            if plans.setdefault(seed, plan) != plan:
                raise ValueError(f"Unpaired sample plan for {stage} seed {seed}")
            if seed in losses.setdefault(code, {}):
                raise ValueError(f"Duplicate endpoint {folder}")
            losses[code][seed] = loss
        models = {}
        for code, members in losses.items():
            nll = {seed: float(np.average(v, weights=cv.val.weight))
                   for seed, v in sorted(members.items())}
            models[code] = dict(oof_nll=float(np.mean(list(nll.values()))), by_seed=nll)
        report["stages"][stage] = dict(models=models, plans=plans,
                                       paired=comparisons(cv, losses) if models else [])
    return report


def display(report):
    print(report["protocol"], "val pairs", report["pairs"], "family folds", report["folds"])
    print("Code = jitter, soft, mirror. Negative paired delta favors the left model.")
    print("Account intervals condition on observed seeds, charts and calibration.")
    for stage, data in report["stages"].items():
        print(stage, "completed", sum(len(m["by_seed"]) for m in data["models"].values()))
        for code, row in data["models"].items():
            seeds = " ".join(f"s{s}={n:.6f}" for s, n in row["by_seed"].items())
            print(f"  {code} OOF NLL {row['oof_nll']:.6f}  {seeds}")
        for row in data["paired"]:
            lo, hi = row["account95"]
            loo = row["leave_family"]
            seeds = " ".join(f"s{s}={n:+.6f}" for s, n in row["by_seed"].items())
            print(f"  {row['contrast']} {row['factor']} {row['delta']:+.6f}  {seeds}"
                  f"  95% [{lo:+.6f}, {hi:+.6f}]"
                  f"  leave-family [{loo['min']:+.6f}, {loo['max']:+.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=(*STAGES, "both"), default="both")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = summarize(args.root, STAGES if args.stage == "both" else (args.stage,))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)
