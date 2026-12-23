"""HA50 comparison on both SV35 test populations, with validation-only calibration.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B scripts/cnn_sv35_nocap_eval.py

O = previous capped HA50, A/B/C/R = no-ceiling BT/saturating/noise/saturating-without-L2.
U/V use native pair scale after averaging d and u separately; Ud/Vd discard u.
The old-test evaluation includes both the new calibration and the matched old
calibration. There is no test fitting, including within subgroups.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_ha50_link as ha, cnn_sv35_ha50_mixture as mixture  # noqa: E402

ROOT = ha.p4.ROOT / "runs/cnn_p4_sv35_nocap"
ARMS = ("O", "A", "B", "C", "U", "R", "V")
SCALED = ("U", "V")
PROTOCOL = "cnn_p4_fixed180_nocap_s1_sv35"
SEEDS = tuple(str(i) for i in ha.ext.SEEDS)
MEMBERS = (*SEEDS, "ensemble")
LINKS = ("bt", "sat", "sat0", "noise")
METRICS = (*LINKS, "acc")


def saturated(x, y, weight, ridge):
    """Same bounds, start, and optimizer in both arms. Only the L2 term changes."""
    w = weight / weight.sum()
    ax = np.abs(x)

    def objective(theta):
        a = np.exp(theta[0])
        denom = 1 + ax * (a / ha.CAP + theta[1])
        z = a * x / denom
        res = w * (expit(z) - y) * z
        dc = -res @ (ax / denom)
        grad = np.array([res.sum() + dc * a / ha.CAP, dc]) + ridge * theta
        loss = w @ (np.logaddexp(0., z) - y * z) + .5 * ridge * (theta @ theta)
        return loss, grad

    bounds = [(-np.log(2.), np.log(2.)), (0., 1.)]
    opt = minimize(objective, [.4, .25], method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"gtol": 1e-8, "ftol": 1e-13, "maxls": 60})
    lo, hi = np.array(bounds).T
    projected = opt.x - np.clip(opt.x - opt.jac, lo, hi)
    if not np.isfinite(opt.fun) or not np.max(np.abs(projected)) < 1e-6:
        raise ValueError((opt.message, opt.x, projected))
    a, c = float(np.exp(opt.x[0])), float(opt.x[1])
    return dict(a=a, c=c, limit=a / (a / ha.CAP + c))


def noise_fit(gap, reverse, weight):
    """Retry a stalled bounded optimizer with the same objective and bounds."""
    try:
        return mixture.fit("noise", gap, reverse, weight)
    except ValueError:
        spec = mixture.SPEC["noise"]
        opt = minimize(mixture.objective, spec["start"], args=("noise", gap, reverse, weight/weight.sum()),
                       method="SLSQP", jac=True, bounds=spec["bounds"],
                       options={"maxiter": 300, "ftol": 1e-14})
        lo, hi = np.array(spec["bounds"]).T
        projected = opt.x - np.clip(opt.x - opt.jac, lo, hi)
        if not np.isfinite(opt.fun) or not np.max(np.abs(projected)) < 1e-6:
            raise ValueError((opt.message, opt.x, projected))
        return opt.x


def fit_links(diff, y, weight):
    """Fit four mappings in a single validation fold. diff is oriented b minus a."""
    beta = ha.du.fit_slope(diff, y, weight)
    x = beta * diff
    reverse = np.where(diff >= 0, 1-y, y)
    k, eps = noise_fit(np.abs(x), reverse, weight)
    return dict(beta=float(beta), sat=saturated(x, y, weight, ha.PENALTY),
                sat0=saturated(x, y, weight, 0.), noise=dict(k=float(k), epsilon=float(eps)))


def noise_logits(x, k, eps):
    if eps == 0.:
        return k * x
    p = eps/2 + (1-eps)*expit(-k*np.abs(x))
    return np.sign(x) * (np.log1p(-p)-np.log(p))


def predict(diff, params):
    x = params["beta"] * diff
    logits = dict(bt=x)
    for key in ("sat", "sat0"):
        a, c = params[key]["a"], params[key]["c"]
        logits[key] = ha.link.saturate(x, a, a / ha.CAP + c)
        if np.any(np.abs(logits[key]) > ha.CAP + 1e-12):
            raise ValueError("Saturation cap exceeded")
    logits["noise"] = noise_logits(x, params["noise"]["k"], params["noise"]["epsilon"])
    if not all(np.isfinite(z).all() and np.array_equal(np.sign(z), np.sign(diff)) for z in logits.values()):
        raise ValueError("Invalid prediction or change in ordering")
    return logits


def losses(diff, y, params):
    result = {k: np.logaddexp(0., z)-y*z for k, z in predict(diff, params).items()}
    # Match EvalSet.evaluate, including the handful of ties after lifting the ceiling.
    result["acc"] = ((1+np.sign(diff))/2 == y).astype(float)
    return result


def available(root=ROOT, parts=("val", "test")):
    return ["O"] + [a for a in ARMS[1:] if all((root/a/s/"result.json").is_file()
                                               and (root/a/s/f"{part}_scores.csv").is_file()
                                               for s in SEEDS for part in parts)]


def load_scores(ds, frames, arms, root=ROOT):
    """Return [d,u] arrays and source fingerprints, verifying one row per chart."""
    if ds.split not in ("val", "test"):
        raise ValueError("Validation or test only")
    scores, hashes = {}, {}
    for arm in arms:
        if arm == "O":
            old, hashes[arm] = ha.load(ds, frames)
            scores[arm] = {s: np.stack((d, np.zeros_like(d))) for s, d in old.items()}
            continue
        if arm not in ARMS:
            raise ValueError(arm)
        members, files = {}, {}
        scores[arm] = members
        hashes[arm] = files
        for s in SEEDS:
            folder = root / arm / s
            f = folder / f"{ds.split}_scores.csv"
            digest = ha.ext.sha(f)
            meta = ha.ext.read(folder / "result.json")
            ha.ext.require(meta["config"], folder, protocol=PROTOCOL, seed=int(s), variant=arm, arm="H60",
                           target=50, random_mirror=True, jitter=True, power=2, scale=.4, od_input="head", sv=False)
            if digest != meta["files"][f.name]:
                raise ValueError(f"Score hash mismatch at {f}")
            model_digest = meta["files"]["final.pt"]
            if (folder / "final.pt").exists() and model_digest != ha.ext.sha(folder / "final.pt"):
                raise ValueError(f"Model hash mismatch at {folder}")
            t = pd.read_csv(f, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
            np.testing.assert_array_equal(sorted(t.index), ds.ids)
            t = t.loc[ds.ids]
            np.testing.assert_array_equal(t.n_frames, [frames[i] for i in ds.ids])
            if "split" in t and not t.split.eq(ds.split).all():
                raise ValueError(f"Invalid split at {f}")
            preds = t[["score", "u"]].to_numpy(float).T
            if (not np.isfinite(preds).all() or np.any(np.abs(preds[1]) > .700001)
                    or (arm not in SCALED and np.any(preds[1] != 0.))):
                raise ValueError(f"Invalid predictions at {f}")
            members[s] = preds
            files[s] = dict(scores=digest, model=model_digest, metadata=ha.ext.sha(folder / "result.json"))
        members["ensemble"] = np.mean([members[s] for s in SEEDS], axis=0)
        if arm in SCALED:
            scores[arm+"d"] = {s: np.stack((d, np.zeros_like(d))) for s, (d, _) in members.items()}
    return scores, hashes


def oriented(ds, pred):
    return ha.du.pair_logits(*pred, ds.ia, ds.ib)


def training_links(new, root, arms):
    """Check the 500k continuation schedule and read the trained (not re-fitted) heads."""
    rows = {"O": {s: [] for s in SEEDS}}
    if arms == ["O"]:
        return rows
    plan_path = root / "plans/plans.json"
    plan = ha.ext.read(plan_path)
    info = new.manifest()
    ha.ext.require(plan, plan_path, protocol=PROTOCOL, manifest=ha.ext.sha(new.SPLIT_INFO),
                   train=info["coverage"]["train"]["rows_sha256"])
    objectives = {"A": ("bt", 0.), "B": ("bounded", .01), "C": ("noise", .001),
                  "R": ("bounded_no_l2", 0.), "U": ("heteroscedastic_bt", 0.),
                  "V": ("heteroscedastic_bounded", .01)}
    for arm in arms:
        if arm == "O":
            continue
        rows[arm] = {}
        objective, ridge = objectives[arm]
        for s in SEEDS:
            ref = plan["plans"][s]
            folder = root / arm / s
            row = ha.ext.read(folder / "result.json")
            if ref["prefix"] != info["plans"][s]["sha256"]:
                raise ValueError(f"Different warm/joint plan at {folder}")
            ha.ext.require(row["config"], folder, objective=objective, ridge=ridge, stage="extension",
                           schedule=ref["digest"], manifest=plan["manifest"], train_rows=plan["train"],
                           offset=ref["steps"][1], steps=ref["steps"][2]-ref["steps"][1],
                           total_views=ref["views"][2], mirror_prob=.5, phase_ms=20, end_lr=.01)
            ha.ext.require(row, folder, val_exact=info["coverage"]["val"]["charts"])
            link = row["link"]
            if len(link) != (2 if arm in ("B", "C", "R", "V") else 0) or not np.isfinite(link).all():
                raise ValueError(f"Unexpected trained link at {folder}")
            rows[arm][s] = link
    for arm in SCALED:
        if arm in rows:
            rows[arm+"d"] = rows[arm]
    return rows


def native_logits(arm, diff, link):
    """Compute uncalibrated logits from the trained heads in float64, with no validation beta."""
    if arm in ("B", "R", "V", "Vd"):
        a, c = np.exp(link[0]), link[1]
        if not (.5-1e-6 <= a <= 2+1e-6 and 0 <= c <= 1):
            raise ValueError("Invalid trained saturating link")
        return ha.link.saturate(diff, a, a / ha.CAP + c)
    if arm == "C":
        k, eps = link
        if not (.5 <= k <= 3 and 0 <= eps <= .300001):
            raise ValueError("Invalid trained noise link")
        return noise_logits(diff, k, eps)
    return diff


def raw_metrics(ds, scores, trained):
    """Validation-free predictor, each seed uses its own fitted head, no added penalty."""
    result = {}
    for arm, members in scores.items():
        by_seed = {}
        for s in SEEDS:
            z = native_logits(arm, oriented(ds, members[s]), trained[arm][s])
            by_seed[s] = float(np.average(np.logaddexp(0., z)-ds.y*z, weights=ds.weight))
        result[arm] = dict(by_seed=by_seed, single=float(np.mean(list(by_seed.values()))))
    return result


def calibrate(ds, scores):
    if ds.split != "val":
        raise ValueError("Links can only be fitted on validation data")
    return {arm: {s: fit_links(oriented(ds, values[s]), ds.y, ds.weight) for s in MEMBERS}
            for arm, values in scores.items()}


def contrasts(arms):
    """Link effects at fixed scores, training effects at fixed links, and native joint changes."""
    names = []
    for a in arms:
        names.extend((f"{a}.{left}", f"{a}.{right}") for left, right in
                     (("sat", "bt"), ("noise", "bt"), ("sat0", "sat"), ("noise", "sat")))
    for a, b in combinations(arms, 2):
        if a in SCALED and b == a+"d":
            a, b = b, a
        names.extend((f"{b}.{key}", f"{a}.{key}") for key in METRICS)
    for a, link in (("B", "sat"), ("C", "noise"), ("R", "sat0")):
        for base in ("O", "A"):
            if a in arms and base in arms:
                names.append((f"{a}.{link}", f"{base}.bt"))
    if "B" in arms and "C" in arms:
        names.append(("C.noise", "B.sat"))
    if "R" in arms and "B" in arms:
        names.append(("R.sat0", "B.sat"))
    return names


def reliability(ds, scores, params, old_gap):
    """Conditional direction errors and predicted reversal rates on fixed old-score bins."""
    bins = {"0-1": (0., 1.), "1-3": (1., 3.), "3-6": (3., 6.),
            "6-9": (6., 9.), "9+": (9., np.inf), "6+": (6., np.inf)}
    out = {}
    for key, (lo, hi) in bins.items():
        use = (old_gap >= lo) & (old_gap < hi)
        if not use.any():
            continue
        w = ds.weight[use]
        y = ds.y[use]
        row = out[key] = dict(pairs=len(w), share=float(w.sum() / ds.weight.sum()), ensemble={})
        for arm, members in scores.items():
            # The same comparisons are retained if this model's ordering differs from O.
            d, u = members["ensemble"]
            diff = ha.du.pair_logits(d, u, ds.ia[use], ds.ib[use])
            logits = predict(diff, params[arm]["ensemble"])
            direction = .5 - np.sign(diff) * (y - .5)
            row["ensemble"][arm] = dict(
                observed=float(np.average(direction, weights=w)),
                predicted={k: float(np.average(expit(-np.abs(z)), weights=w)) for k, z in logits.items()},
            )
    total = sum(z["share"] for k, z in out.items() if k != "6+")
    np.testing.assert_allclose(total, 1., atol=1e-12, rtol=0.)
    return out


def paired(ds, family, use, values, pairs, draws):
    """Pair each loss/accuracy difference on exactly the same account draws."""
    w = ds.weight[use]
    data = {k: v[use] for k, v in values.items()}
    means = {k: float(w @ v / w.sum()) for k, v in data.items()}
    out = dict(metrics=means, share=float(w.sum()/ds.weight.sum()), pairs=len(w))
    if not draws:
        return out
    ci = ha.study.account_intervals(ds.account[use], w, data, pairs, draws)
    loo = ha.study.leave_family(family[ds.ia[use]], family[ds.ib[use]], w, data, pairs)
    out["contrasts"] = {
        f"{a}-{b}": dict(delta=means[a]-means[b], account95=ci[f"{a}-{b}"],
                         leave_family=loo.get(f"{a}-{b}"))
        for a, b in pairs
    }
    return out


def evaluate(ds, scores, params, frames, family, draws=ha.study.DRAWS):
    """No fitting. Individual-seed summaries, and paired comparisons for single and ensemble."""
    if ds.split != "test":
        raise ValueError("Expected a test population")
    if set(scores) != set(params) or "O" not in scores:
        raise ValueError("Expected one set of fixed validation parameters per model")
    old_gap = np.abs(oriented(ds, scores["O"]["ensemble"]))
    duration = ha.study.duration_masks(ds, frames)
    gaps = {"lt1": old_gap < 1., "lt3": old_gap < 3., "ge3": old_gap >= 3., "ge6": old_gap >= 6.}
    masks = {"all": duration["all"], **gaps, **{cell: duration[cell] for cell in ha.study.CELLS}}
    groups = {k: v for k, v in masks.items() if v.any()}
    comparisons = contrasts(list(scores))
    report = dict(coverage=ds.coverage, ties=int(np.sum(ds.y == .5)), by_seed={},
                  reliability=reliability(ds, scores, params, old_gap))
    w = ds.weight
    for mode in ("single", "ensemble"):
        fields = {}
        for arm, members in scores.items():
            by_seed = report["by_seed"].setdefault(arm, {})
            for s in (SEEDS if mode == "single" else ("ensemble",)):
                values = losses(oriented(ds, members[s]), ds.y, params[arm][s])
                if mode == "single":
                    by_seed[s] = {k: float(w @ v / w.sum()) for k, v in values.items()}
                for k, v in values.items():
                    key = arm + "." + k
                    if key in fields:
                        fields[key] += v
                    else:
                        fields[key] = v
            if mode == "single":
                for k in METRICS:
                    fields[f"{arm}.{k}"] /= len(SEEDS)
        results = report[mode] = {
            group: paired(ds, family, use, fields, comparisons, draws if group in gaps or group == "all" else 0)
            for group, use in groups.items()
        }
        for k, value in results["all"]["metrics"].items():
            for cells in (ha.study.CELLS, ("lt3", "ge3")):
                mean = sum(results[c]["share"]*results[c]["metrics"][k] for c in cells if c in results)
                np.testing.assert_allclose(value, mean, atol=1e-12, rtol=0)
        del fields
    return report


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def check_old(report, key):
    """Reproduce the frozen old test when using its original validation set."""
    ref = ha.ext.read(ha.OUT / "heldout.json")["modes"][key]["results"]
    for mode in ("single", "ensemble"):
        row = report[mode]["all"]["metrics"]
        for link in ("bt", "sat", "acc"):
            np.testing.assert_allclose(row[f"O.{link}"], ref[mode]["correct" if link == "acc" else link],
                                       atol=2e-11, rtol=0.)
    for s in SEEDS:
        for link in ("bt", "sat"):
            np.testing.assert_allclose(report["by_seed"]["O"][s][link], ref[s][link], atol=2e-11, rtol=0.)


def run(arms, root=ROOT):
    from dcr import cnn_p4_nocap as new

    if new.PROTOCOL != PROTOCOL:
        raise ValueError("Wrong no-ceiling protocol")
    if "O" not in arms or len(set(arms)) != len(arms) or set(arms) - set(available(root)):
        raise ValueError(f"Incomplete arms {arms}, available {available(root)}")
    arms = [a for a in ARMS if a in arms]
    out = root / "eval" / "".join(arms)
    out.mkdir(parents=True, exist_ok=True)
    sources = {"new": new, "old": ha.p4}
    frames = new.ChartCache().frames
    family = new.chart_table().beatmapset_id
    modes = {"full": False, "dan": True}
    fit = dict(arms=arms, training_links=training_links(new, root, arms),
               protocols={k: s.PROTOCOL for k, s in sources.items()},
               manifests={k: ha.ext.sha(s.SPLIT_INFO) for k, s in sources.items()},
               code={p.name: ha.ext.sha(p) for p in (Path(__file__), Path(ha.__file__), Path(mixture.__file__))},
               sat_penalty=ha.PENALTY, sat0_penalty=0., cap=ha.CAP, noise_penalty=mixture.RIDGE,
               noise_spec=mixture.SPEC["noise"], calibration={})
    for source, api in sources.items():
        data = fit["calibration"][source] = {}
        for key, dan in modes.items():
            ds = api.evaluation("val", dan=dan)
            scores, files = load_scores(ds, frames, arms, root)
            data[key] = dict(coverage=ds.coverage, files=files, parameters=calibrate(ds, scores))
            print("Fit", source, key, len(ds.y), "pairs", flush=True)
    pinned = out / "val_fit.json"
    write(pinned, fit)
    frozen = ha.ext.read(pinned)
    result = dict(val_sha256=ha.ext.sha(pinned), arms=arms, draws=ha.study.DRAWS, tests={})
    for target, api in sources.items():
        block = result["tests"][target] = {}
        for key, dan in modes.items():
            ds = api.evaluation("test", dan=dan)
            scores, files = load_scores(ds, frames, arms, root)
            test = block[key] = dict(files=files, calibrated={},
                                     native=raw_metrics(ds, scores, frozen["training_links"]))
            for source in ("new",) if target == "new" else ("new", "old"):
                fitted = frozen["calibration"][source][key]
                for arm in arms:
                    for s in SEEDS:
                        if files[arm][s]["model"] != fitted["files"][arm][s]["model"]:
                            raise ValueError(f"Test endpoint changed: {arm}/{s}")
                report = evaluate(ds, scores, fitted["parameters"], [frames[i] for i in ds.ids],
                                  family.loc[ds.ids].to_numpy())
                test["calibrated"][source] = report
                if target == source == "old":
                    check_old(report, key)
                print(target, key, "calibration", source, flush=True)
                for mode in ("single", "ensemble"):
                    print(mode, {k: round(v, 6) for k, v in report[mode]["all"]["metrics"].items()}, flush=True)
    write(out / "heldout.json", result)
    print("Wrote", out, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, help="Default to O and all completed arms")
    args = parser.parse_args()
    run(args.arms or available())
