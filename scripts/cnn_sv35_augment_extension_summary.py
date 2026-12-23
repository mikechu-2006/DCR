"""Read-only, validation-only audit of HA continuation and original H60 controls.

python -B scripts/cnn_sv35_augment_extension_summary.py [--root DIR] [--json]

All evaluation uses one fixed chart-family five-fold split. The primary statistic
averages separately scored single networks. Three-member ensembles appear only
when all paired seeds exist. Interim steps remain provisional until their parent
endpoint publishes a digest manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_train import plan_digest  # noqa: E402
from scripts import cnn_sv35_equiv_summary as audit  # noqa: E402
from scripts.cnn_sv35_seed_lr_summary import validate_val  # noqa: E402

p4, study, sha, require = audit.p4, audit.study, audit._sha, audit.require
ROOT = audit.ROOT / "extension"
SOLO = p4.RUN_DIR / "seedmerge/continue"
SEEDS = audit.SEEDS
STAGES = (50, 70, 90)
MODES = ("single", "raw_mean", "logit_mean")


def read(path):
    return json.loads(path.read_text())


def measure(cv, scores):
    """Return per-pair NLL for each seed, plus full three-member ensembles."""
    ds = cv.val

    def fit(raw):
        out = cv.crossfit(raw, by="family", include_length=False)
        return out["global_beta"] * (raw[ds.ib] - raw[ds.ia])

    def bce(z):
        return np.logaddexp(0., z) - ds.y * z

    logits = {s: fit(x) for s, x in scores.items()}
    losses = {s: bce(z) for s, z in logits.items()}
    if set(scores) == set(SEEDS):
        losses["raw_mean"] = bce(fit(np.mean(list(scores.values()), axis=0)))
        losses["logit_mean"] = bce(np.mean(list(logits.values()), axis=0))
    return losses


def averages(cv, values):
    """Use the original global slopes and record weights in every duration cell."""
    w = cv.val.weight
    nll = float(np.average(values, weights=w))
    duration = {}
    total = 0.
    for cell in study.CELLS:
        use = cv.masks[cell]
        if use.any():
            duration[cell] = float(np.average(values[use], weights=w[use]))
            total += duration[cell] * w[use].sum()
    np.testing.assert_allclose(total/w.sum(), nll, rtol=0, atol=1e-12)
    return nll, duration


def combine(cv, losses, coefficients, *, paired):
    """Take differences per matched seed and pair before resampling accounts."""
    ds = cv.val
    seeds = sorted(set(SEEDS).intersection(*(losses[k] for k in coefficients)))
    if not seeds:
        return None

    def total(i):
        return sum(factor * losses[k][i] for k, factor in coefficients.items())

    single = {s: total(s) for s in seeds}
    values = {"single": np.mean(list(single.values()), axis=0)}
    if len(seeds) == len(SEEDS):
        values.update({mode: total(mode) for mode in MODES[1:]})
    out = dict(seeds=seeds, complete=len(seeds) == len(SEEDS))
    if paired:
        names = [(k, "zero") for k in values]
        v = dict(values, zero=np.zeros_like(ds.weight))
        ci = study.account_intervals(ds.account, ds.weight, v, names, study.DRAWS)
        loo = study.leave_family(cv.family[ds.ia], cv.family[ds.ib], ds.weight, v, names)
    for mode, x in values.items():
        mean, duration = averages(cv, x)
        row = out[mode] = dict(duration=duration)
        if paired:
            row.update(delta=mean, account95=ci[mode + "-zero"], leave_family=loo[mode + "-zero"])
        else:
            row["nll"] = mean
    per_seed = {s: averages(cv, x) for s, x in single.items()}
    out["single"]["by_seed"] = {s: x[0] for s, x in per_seed.items()}
    out["single"]["duration_by_seed"] = {s: x[1] for s, x in per_seed.items()}
    return out


def analyze(cv, raw):
    """Point keys encode nominal comparisons in ten thousands, for example HA@50."""
    losses = {k: measure(cv, v) for k, v in raw.items() if v}
    models = {k: combine(cv, losses, {k: 1}, paired=False) for k in losses}
    paired = {}

    def add(name, terms):
        if terms.keys() <= losses.keys():
            row = combine(cv, losses, terms, paired=True)
            if row is not None:
                paired[name] = dict(coefficients=terms, **row)

    def compare(left, right):
        if left != right:
            add(f"{left}-{right}", {left: 1, right: -1})

    for point in models:
        arm, k = point.split("@")
        compare(point, "H60@30")
        if k != "30":
            compare(point, "HA@30")
        if arm != "HA" or k == "30":
            continue
        compare(point, f"H60@{k}")
        add(f"DID@{k}", {point: 1, "HA@30": -1, f"H60@{k}": -1, "H60@30": 1})
        if int(k) > 50:
            compare(point, "HA@50")
        if int(k) > 70:
            compare(point, "HA@70")
    weights = cv.val.weight
    duration = {cell: dict(pairs=int(cv.masks[cell].sum()),
                           share=float(weights[cv.masks[cell]].sum() / weights.sum()))
                for cell in study.CELLS}
    return dict(protocol=p4.PROTOCOL, pairs=len(cv.val.y), folds=audit.N_FOLDS,
                fold_seed=cv.fold_seed, draws=study.DRAWS, duration=duration,
                models=models, paired=paired)


def digest_state(model):
    h = hashlib.sha256()
    for name, tensor in model.items():
        h.update(name.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def checkpoint(path, name="final.pt"):
    return torch.load(path / name, map_location="cpu", weights_only=True)


def verify_model(ck, cfg, row, path):
    if (ck["config"] != cfg or digest_state(ck["model"]) != row["state"]
            or ck["model"]["od_slope"].item() != row["od_slope"]
            or ck["model"]["local.conv1.weight"][:, 12:].count_nonzero()):
        raise ValueError(f"Invalid model at {path}")


def verify_endpoint(path, row):
    """Only the declared development artifacts can be touched."""
    cfg = row["config"]
    files = {"val_scores.csv", "final.pt", "train_scores.csv"}
    for step in cfg["intermediate"]:
        files.update({f"step{step}/val_scores.csv", f"step{step}/metrics.json"})
        if cfg.get("stage") == "extension":
            files.add(f"step{step}/snapshot.pt")
    if (files != set(row["files"]) or
            any(sha(path / name) != row["files"][name] for name in files)):
        raise ValueError(f"Unexpected manifest or changed output at {path}")
    verify_model(checkpoint(path), cfg, row, path)


def verify_probe(path, info, cfg, step, total, sample):
    """Training probes use the first 256 draws of the original paired plan."""
    probe = info["train_probe"]
    require(probe, path, step=cfg["offset"]+step, views=total, **sample)
    if not np.isfinite(probe["loss"]) or probe["loss"] < 0:
        raise ValueError(f"Invalid training probe at {path}")
    if step < cfg["steps"]:
        ck = checkpoint(path, "snapshot.pt")
        require(ck, path, step=step)
        verify_model(ck, cfg, info, path)
    return probe


def quarters(n):
    return {round(n * i / 4): 5 * i for i in (1, 2, 3)}


def verify_solo(seed, path, row, segment, source):
    """Original 500k control resets AdamW on the same fresh continuation."""
    cfg = row["config"]
    require(cfg, path, seed=seed, protocol=p4.PROTOCOL, recipe="joint-lower-restart",
            arm="solo", source={str(seed): sha(source / "final.pt")},
            initial=digest_state(checkpoint(source)["model"]), sha=plan_digest(segment),
            steps=len(segment), additional=sum(len(b[1]) for b in segment),
            intermediate=list(quarters(len(segment))),
            script=sha(p4.ROOT / "scripts/cnn_sv35_merge_train.py"),
            trainer=sha(p4.ROOT / "scripts/cnn_sv35_seed_train.py"),
            rates=sha(p4.ROOT / "scripts/cnn_sv35_seed_tail.py"))
    verify_endpoint(path, row)


def milestones(n, target):
    return {round(n*i/20): target - 20 + i for i in (2, 4, 5, 6, 8, 10, 12, 14, 15, 16, 18)}


def verify_config(folder, cfg, seed, target, plan, offset, n, draws, source):
    """Check the fresh plan independently against the original schedule prefix."""
    segment = plan[offset:offset+n]
    schedule = milestones(n, target)
    parent = checkpoint(source)
    require(cfg, folder, protocol=p4.PROTOCOL, seed=seed, stage="extension",
            target=target, arm="H60", code="HA", c2=False, relative=False,
            precision="bf16", sv=False, od_input="head", power=2, scale=.4, objective="bt",
            jitter=True, random_mirror=True, mirror_prob=.5, phase_ms=20, soft=False,
            soft_pool=False, views_per_chart=1, parameters=578274, end_lr=.01,
            recipe="joint-lower-restart", stats=sha(study.ROOT / "stats.json"),
            schedule=p4.manifest()["plans"][str(seed)]["sha256"], steps=n,
            offset=offset, views=int(draws[offset+n]-draws[offset]), total_views=int(draws[offset+n]),
            plan=plan_digest(segment), parent=sha(source / "final.pt"),
            prefix=plan_digest(plan[:offset]), through=plan_digest(plan[:offset+n]),
            initial=digest_state(parent["model"]), intermediate=list(schedule),
            script=sha(p4.ROOT / "scripts/cnn_sv35_augment_extension.py"),
            rates=sha(p4.ROOT / "scripts/cnn_sv35_seed_tail.py"),
            reference=sha(p4.ROOT / "scripts/cnn_sv35_seed_lr.py"),
            sources=parent["config"]["sources"], events=parent["config"]["events"],
            max_frames=parent["config"]["max_frames"],
            milestones={str(s): k for s, k in schedule.items()})


def load_scores(cv, root):
    """No train/evaluation outcomes outside the development partitions are used."""
    raw, points = {}, {}

    def add(key, seed, scores, **metadata):
        if seed in raw.setdefault(key, {}):
            raise ValueError(f"Duplicate point {key} seed {seed}")
        raw[key][seed] = scores
        points.setdefault(key, {})[seed] = metadata

    for s in SEEDS:
        spec = p4.manifest()["plans"][str(s)]
        end, count = spec["end"]
        n = end - spec["warm"][0]
        orig = study.ROOT / str(s) / "H60"
        source = audit.ROOT / "HA" / str(s) / "joint"
        for code in ("HA", "H60"):
            add(code + "@30", s, audit.endpoint(cv, audit.ROOT, code, s),
                step=n, global_step=end, views=count, provisional=False)

        # Prefixes with a different stopping budget share the very same draws.
        last = max((t for t in STAGES if (Path(root) / str(t) / str(s)).is_dir()), default=50)
        plan = p4.training_plan(s, (last+10)*10_000)
        draws = np.r_[0, np.cumsum([len(item[1]) for item in plan])]
        sample = dict(pairs=int(draws[256]), charts=len({i for item in plan[:256] for i in item[0]}))
        if (len(plan) < end+(STAGES.index(last)+1)*n or plan_digest(plan[:end]) != spec["sha256"]
                or draws[end] != count):
            raise ValueError(f"Invalid fresh continuation prefix seed {s}")
        solo = SOLO / f"solo{s}"
        reference = read(solo / "result.json")
        verify_solo(s, solo, reference, plan[end:end+n], orig)
        for j, k in (*quarters(n).items(), (n, 20)):
            folder = solo if j == n else solo / f"step{j}"
            row = reference if j == n else read(folder / "metrics.json")
            add(f"H60@{30+k}", s, validate_val(cv, folder, row), step=j,
                global_step=end+j, views=int(draws[end+j]), provisional=False)

        for index, target in enumerate(STAGES[:STAGES.index(last)+1]):
            folder = Path(root) / str(target) / str(s)
            offset = end + n*index
            complete = (folder / "result.json").is_file()
            if not complete and not (folder / "config.json").is_file():
                break
            row = read(folder / "result.json") if complete else None
            cfg = read(folder / "config.json") if (folder / "config.json").is_file() else row["config"]
            verify_config(folder, cfg, s, target, plan, offset, n, draws, source)
            if complete:
                if cfg != row["config"]:
                    raise ValueError(f"Different local and final config at {folder}")
                verify_endpoint(folder, row)
            for j, k in (*milestones(n, target).items(), (n, target)):
                if j == n:
                    if not complete:
                        continue
                    point, info = folder, row
                else:
                    point = folder / f"step{j}"
                    if not all((point / f).is_file() for f in ("metrics.json", "val_scores.csv", "snapshot.pt")):
                        if complete:
                            raise ValueError(f"Missing published snapshot {point}")
                        continue
                    info = read(point / "metrics.json")
                total = int(draws[offset+j])
                probe = verify_probe(point, info, cfg, j, total, sample)
                add(f"HA@{k}", s, validate_val(cv, point, info), step=j,
                    global_step=offset+j, views=total, provisional=not complete,
                    train_probe=probe)
            if not complete:
                break
            source = folder
    return raw, points


def summarize(root=ROOT):
    cv = audit.CalibrationCV()
    raw, points = load_scores(cv, root)
    report = analyze(cv, raw)
    report["points"] = points
    report["budget"] = budget(report["models"])
    return report


def budget(models):
    """Use completed stage endpoints only. The tolerance is a compute preference."""
    done = [k for k in (30, 50, 70, 90) if models.get(f"HA@{k}", {}).get("complete")]
    if done != [30, 50, 70, 90][:len(done)]:
        raise ValueError("Missing earlier stage")
    if not done:
        return dict(completed=[], continue_to_90=None)

    def best(stages):
        return min(stages, key=lambda k: models[f"HA@{k}"]["single"]["nll"])

    out = dict(completed=done, best_single=best(done), continue_to_90=None)
    if 70 not in done:
        return out
    reference = best([30, 50])
    current, old = models["HA@70"], models[f"HA@{reference}"]
    gain = old["single"]["nll"] - current["single"]["nll"]
    ensemble_delta = current["raw_mean"]["nll"] - old["raw_mean"]["nll"]
    wins = sum(x < old["single"]["by_seed"][i] for i, x in current["single"]["by_seed"].items())
    passed = gain >= .0005 - 1e-12 and wins >= 2 and ensemble_delta <= .0005 + 1e-12
    return dict(out, reference=reference, mean_gain=gain, seeds_improved=wins,
                raw_mean_delta=ensemble_delta, continue_to_90=bool(passed))


def display(report):
    print("HA budget", report.get("budget"))
    print(report["protocol"], "family folds", report["folds"], "validation pairs", report["pairs"])
    print("Primary NLL averages per-seed losses. * identifies provisional points.")
    print("point      seeds single    raw_mean  logit_mean  delta vs HA@30  vs H60@30")
    for k in sorted(report["models"], key=lambda key: (int(key.split("@")[1]), key)):
        row = report["models"][k]
        flag = "*" if any(r["provisional"] for r in report["points"][k].values()) else ""
        values = [f"{row[mode]['nll']:.6f}" if mode in row else "       -" for mode in MODES]
        for ref in ("HA@30", "H60@30"):
            contrast = report["paired"].get(f"{k}-{ref}")
            values.append(f"{contrast['single']['delta']:+.6f}" if contrast else "        -")
        print(f"{k+flag:<10} {len(row['seeds'])}/3", *values, row["single"]["by_seed"])
    for key in ("HA@30-H60@30", "H60@50-H60@30", "HA@50-HA@30",
                "HA@50-H60@50", "DID@50", "HA@70-HA@50", "HA@90-HA@70"):
        if key in report["paired"]:
            entry = report["paired"][key]
            row = entry["single"]
            lo, hi = row["account95"]
            loo = row["leave_family"]
            print(f"{key} seeds={entry['seeds']} delta={row['delta']:+.6f}"
                  f" account 95% [{lo:+.6f}, {hi:+.6f}]"
                  f" leave-family [{loo['min']:+.6f}, {loo['max']:+.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = summarize(args.root)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
