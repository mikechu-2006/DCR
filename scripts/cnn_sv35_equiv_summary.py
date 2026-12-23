"""Audit M/H60, C2, C2+event and random augmentation on P4/SV35 validation.

Run with --progress to inspect the local logs without loading any records.
The default includes only completed joint stages and pairs equal seed IDs.
Single-model NLL averages independent losses. The separate three-member
ensemble averages per-member cross-fitted logits before computing NLL.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_calibration import (  # noqa: E402
    CalibrationCV, N_FOLDS, _sha, fit_slope, make_folds, p4, study,
)

ROOT = p4.RUN_DIR / "equiv"
BASE = ("M", "H60")
AUGMENTED = ("MA", "HA")
NEW = ("MC", "HC", "MT", "HT", *AUGMENTED)
SEEDS = (0, 1, 2)
PAIRS = (("MC", "M"), ("HC", "H60"), ("MT", "MC"), ("HT", "HC"),
         ("MT", "M"), ("HT", "H60"), ("H60", "M"), ("HC", "MC"), ("HT", "MT"),
         ("MA", "M"), ("HA", "H60"), ("MA", "MC"), ("HA", "HC"), ("HA", "MA"))


def progress(root):
    """Status of files seen on this host, not a remote liveness check."""
    status = {}
    plans = p4.manifest()["plans"]
    for code in NEW:
        runs = status[code] = {}
        for seed in SEEDS:
            path = Path(root) / code / str(seed)
            if (path / "joint/result.json").is_file():
                runs[seed] = "published"
                continue
            warm = (path / "warm/result.json").is_file()
            runs[seed] = "warm done" if warm else "pending"
            if (path / "train.log").is_file():
                current = "warm"
                for line in (path / "train.log").read_text(errors="replace").splitlines():
                    if m := re.match(r"Starting \w+ \d+ (warm|joint) ", line):
                        current = m[1]
                    elif m := re.match(r"Batch (\d+) loss ", line):
                        if current == "joint" or not warm:
                            runs[seed] = f"{current} batch {m[1]}"
                    elif m := re.match(r"Step (\d+) (\d+) ", line):
                        stage = ("warm" if int(m[2]) == plans[str(seed)]["warm"][0]
                                 else "joint")
                        if stage == "joint" or not warm:
                            runs[seed] = f"{stage} {m[1]}/{m[2]}"
                    elif line.startswith("Traceback "):
                        runs[seed] = "error in log"
    return status


def require(cfg, path, **expected):
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Unexpected {key} at {path}")


@lru_cache(maxsize=3)
def stage_plans(seed):
    """Reconstruct both supervised plan segments once per active seed."""
    from dcr.cnn_history_train import plan_digest

    plan = p4.training_plan(seed)
    cut = p4.manifest()["plans"][str(seed)]["warm"][0]
    return dict(warm=plan_digest(plan[:cut]), joint=plan_digest(plan[cut:]))


def endpoint(cv, root, code, seed):
    """Validate training identity, warm provenance, final checkpoint and CSV."""
    import torch

    plan = p4.manifest()["plans"][str(seed)]
    steps, views = plan["end"]
    cut, warm_views = plan["warm"]
    baseline = code in BASE
    folder = (study.ROOT / str(seed) / code if baseline
              else Path(root) / code / str(seed) / "joint")
    row = json.loads((folder / "result.json").read_text())
    cfg = row if baseline else row["config"]
    require(cfg, folder, seed=seed, protocol=p4.PROTOCOL, stage="joint", sv=False,
            od_input="head", power=2, scale=.4, precision="bf16", objective="bt")
    stats = _sha(study.ROOT / "stats.json")
    if baseline:
        warm = (folder if code == "M" else folder.parent / "S") / "warm"
        require(cfg, folder, arm=code, steps=steps, views=views, budget=300000,
                primary="full", active_cnn_channels=12, active_raw_channels=0,
                schedule_sha256=plan["sha256"], protocol_sha256=_sha(p4.SPLIT_INFO),
                stats_sha256=stats, cache_sha256=cv.index_sha,
                warm_sha256=_sha(warm / "final.pt"))
        hashes = {"final.pt": row["checkpoint_sha256"], "val_scores.csv": row["val_scores_sha256"]}
    else:
        warm = folder.parent / "warm"
        parent = json.loads((warm / "result.json").read_text())
        warm_sha = _sha(warm / "final.pt")
        schedule = stage_plans(seed)
        augmented = code in AUGMENTED
        cnn_parameters, hybrid_parameters = (503490, 578274) if augmented else (251746, 289138)
        shared = dict(code=code, seed=seed, protocol=p4.PROTOCOL, schedule=plan["sha256"],
                      stats=stats, end_lr=.1, sv=False, od_input="head", power=2,
                      scale=.4, precision="bf16", objective="bt", c2=not augmented,
                      relative=code.endswith("T"))
        if augmented:
            shared.update(jitter=True, random_mirror=True, mirror_prob=.5,
                          phase_ms=20, soft=False, soft_pool=False, views_per_chart=1)
        require(parent["config"], warm, **shared, stage="warm", offset=0,
                arm="M" if code.startswith("M") else "S", parameters=cnn_parameters,
                steps=cut, views=warm_views, plan=schedule["warm"])
        require(parent["files"], warm, **{"final.pt": warm_sha})
        require(cfg, folder, **shared, offset=cut, steps=steps-cut,
                arm="M" if code.startswith("M") else "H60",
                parameters=cnn_parameters if code.startswith("M") else hybrid_parameters,
                views=views-warm_views, plan=schedule["joint"], warm=warm_sha)
        hashes = row["files"]
    for key in ("final.pt", "val_scores.csv"):
        if hashes[key] != _sha(folder / key):
            raise ValueError(f"Bad digest for {folder / key}")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if baseline:
        require(row, folder, **ck["config"])
        # Remote M archives keep the same config inside the verified checkpoint
        # and result JSON, but may omit the redundant standalone copy.
        if (folder / "config.json").exists() and ck["config"] != json.loads((folder / "config.json").read_text()):
            raise ValueError(f"Bad baseline config at {folder}")
    else:
        digest = hashlib.sha256()
        for name, val in ck["model"].items():
            digest.update(name.encode())
            digest.update(val.contiguous().numpy().tobytes())
        if (ck["config"] != cfg or digest.hexdigest() != row["state"]
                or ck["model"]["od_slope"].item() != row["od_slope"]):
            raise ValueError(f"Bad joint checkpoint at {folder}")
    scores = cv.read_scores(folder / "val_scores.csv")
    mapping = dict(zip(cv.val.ids, scores, strict=True))
    for key, beta in ([("validation", None)] if baseline else [("val", None), ("unscaled", 1.)]):
        for metric, value in cv.val.evaluate(mapping, beta=beta).items():
            if not np.isclose(value, row[key][metric], atol=1e-9, rtol=1e-9):
                raise ValueError(f"Bad {key}/{metric} at {folder}")
    return scores


def analyze(ds, family, folds, scores, duration_masks=None):
    """Each validation pair is scored exactly once outside both endpoint folds."""
    covered = np.concatenate([ev for _, _, ev in folds])
    np.testing.assert_array_equal(np.sort(covered), np.arange(len(ds.y)))

    def loss(logit):
        return np.logaddexp(0., logit) - ds.y * logit

    def avg(v):
        return float(np.average(v, weights=ds.weight))

    def logits(raw):
        dz = raw[ds.ib] - raw[ds.ia]
        result = np.empty_like(dz)
        for _, fit, ev in folds:
            result[ev] = fit_slope(dz[fit], ds.y[fit], ds.weight[fit]) * dz[ev]
        return result

    models, singles, ensembles = {}, {}, {}
    for code, members in scores.items():
        if not members:
            continue
        z = {seed: logits(raw) for seed, raw in members.items()}
        singles[code] = {seed: loss(v) for seed, v in z.items()}
        nll = {seed: avg(v) for seed, v in singles[code].items()}
        row = models[code] = dict(oof=float(np.mean(list(nll.values()))), by_seed=nll)
        if set(z) == set(SEEDS):
            ensembles[code] = loss(np.mean(list(z.values()), axis=0))
            row["oof_mean"] = avg(ensembles[code])
            row["score_avg_refit"] = avg(loss(logits(np.mean(list(members.values()), axis=0))))

    paired, differences, by_seed = {}, {}, {}
    for left, right in PAIRS:
        common = sorted(singles.get(left, {}).keys() & singles.get(right, {}).keys())
        if not common:
            continue
        key = f"{left}-{right}"
        v = {i: singles[left][i] - singles[right][i] for i in common}
        by_seed[key] = v
        differences[key] = np.mean(list(v.values()), axis=0)
        row = paired[key] = dict(delta=avg(differences[key]),
                                 by_seed={i: avg(v[i]) for i in common})
        if len(common) == 3:
            row["oof_mean_delta"] = avg(ensembles[left] - ensembles[right])
    if differences:
        pairs = [(k, "zero") for k in differences]
        differences["zero"] = np.zeros_like(ds.weight)
        ci = study.account_intervals(ds.account, ds.weight, differences, pairs, study.DRAWS)
        loo = study.leave_family(family[ds.ia], family[ds.ib], ds.weight, differences, pairs)
        for key, row in paired.items():
            row.update(account95=ci[key + "-zero"], leave_family=loo[key + "-zero"])
    result = dict(pairs=len(ds.y), models=models, paired=paired)
    if duration_masks is not None:
        # Keep the global held-out slopes and record weights in all six cells.
        groups = {cell: duration_masks[cell] for cell in study.CELLS}
        np.testing.assert_array_equal(np.sum(list(groups.values()), axis=0), np.ones(len(ds.y)))
        result["duration"] = {}
        for cell, mask in groups.items():
            w = ds.weight[mask]
            if not len(w):
                continue
            means = {k: float(np.average(np.mean(list(v.values()), axis=0)[mask], weights=w))
                     for k, v in singles.items() if len(v) == len(SEEDS)}
            deltas = {k: float(np.average(differences[k][mask], weights=w)) for k in paired}
            seeds = {k: {s: float(np.average(v[mask], weights=w)) for s, v in vs.items()}
                     for k, vs in by_seed.items()}
            loo = study.leave_family(family[ds.ia[mask]], family[ds.ib[mask]], w,
                                     {k: v[mask] for k, v in differences.items()},
                                     [(k, "zero") for k in paired])
            result["duration"][cell] = dict(pairs=int(mask.sum()), share=float(w.sum()/ds.weight.sum()),
                                             complete_models=means, paired=deltas, by_seed=seeds,
                                             leave_family={k: loo[k+"-zero"] for k in paired if k+"-zero" in loo})
        # Post-hoc check of the sign reversal in the third augmentation run.
        result["long_diagnostic"] = {}
        for group, mask in (("LL", groups["LL"]), ("other", ~groups["LL"])):
            if not mask.any():
                continue
            w = ds.weight[mask]
            sample = {f"{key}_{s}": v[mask] for key in ("MA-M", "HA-H60")
                      for s, v in by_seed.get(key, {}).items()}
            if not sample:
                continue
            loo = study.leave_family(family[ds.ia[mask]], family[ds.ib[mask]], w,
                                     dict(sample, zero=np.zeros_like(w)), [(k, "zero") for k in sample])
            result["long_diagnostic"][group] = {
                k: dict(delta=float(np.average(v, weights=w)), leave_family=loo.get(k+"-zero"))
                for k, v in sample.items()}
    return result


def summarize(root=ROOT):
    state = progress(root)
    cv = CalibrationCV()
    scores = {code: {s: endpoint(cv, root, code, s) for s in SEEDS
                     if code in BASE or state[code][s] == "published"}
              for code in (*BASE, *NEW)}
    dan = p4.evaluation("val", dan=True)
    if dan.ids != cv.val.ids:
        raise ValueError("Mismatched validation chart order")
    folds = list(make_folds(dan, cv.family, "family", cv.fold_seed))
    return dict(protocol=p4.PROTOCOL, folds=N_FOLDS, draws=study.DRAWS, progress=state,
                full=analyze(cv.val, cv.family, cv.folds["family"], scores, cv.masks),
                dan=analyze(dan, cv.family, folds, scores))


def display(report):
    for code, runs in report["progress"].items():
        print(code, " ".join(f"s{s}={status}" for s, status in runs.items()))
    if "full" not in report:
        return
    print("Family 5-fold validation. Deltas use matched seeds only. Lower is better.")
    print("Account intervals condition on the observed charts, models and fitted slopes.")
    for name in ("full", "dan"):
        table = report[name]
        print(name, table["pairs"], "pairs")
        for code, row in table["models"].items():
            nll = " ".join(f"s{k}={v:.6f}" for k, v in row["by_seed"].items())
            separate = (f" ensemble={row['oof_mean']:.6f} score_refit={row['score_avg_refit']:.6f}"
                        if "oof_mean" in row else " partial")
            print(f"  {code} single={row['oof']:.6f} {nll}{separate}")
        for key, row in table["paired"].items():
            seeds = " ".join(f"s{k}={v:+.6f}" for k, v in row["by_seed"].items())
            lo, hi = row["account95"]
            loo = row["leave_family"]
            print(f"  {key} Δ={row['delta']:+.6f} {seeds} 95% [{lo:+.6f}, {hi:+.6f}]"
                  f" leave-family [{loo['min']:+.6f}, {loo['max']:+.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = dict(progress=progress(args.root)) if args.progress else summarize(args.root)
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        display(results)
