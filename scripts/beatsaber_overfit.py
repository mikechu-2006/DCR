"""Fixed-weight replay on identical chart pools with different sources of labels."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_player_oracle import (
    DATA,
    RUN,
    bs,
    development_rows,
    edges,
    compress,
    fitted,
)
from scripts.beatsaber_njs_validate import STEM64, digest, protocol, validate_data

SEED = 20261228
TIMES = (200000, 300000)


def replay_ids(n):
    return np.sort(np.random.default_rng(SEED).choice(n, 512, replace=False))


def filtered(table, ids):
    """Rebuild comparison periods on a fixed pool, before seeing model outputs."""
    remap = np.full(len(table.boards), -1, dtype=np.int32)
    remap[ids] = np.arange(len(ids))
    selected = remap[table.index] >= 0
    k = np.add.reduceat(selected, table.offsets[:-1])
    take = selected & np.repeat(k >= 2, np.diff(table.offsets))
    return bs.Pairs(
        "diagnostic",
        [table.boards[i] for i in ids],
        table.families[ids],
        np.r_[0, np.cumsum(k[k >= 2])],
        remap[table.index[take]],
        table.acc[take],
    )


def pair_table(table):
    a, b, y, w = [np.concatenate(z) for z in list(zip(*edges(table)))[:4]]
    assert np.isclose(w.sum(), len(table.index))
    return a, b, y, w


def read_snapshot(directory, s, t, n, ids, *, folder=RUN, config=None, expected=None):
    root = folder / f"seed{s}"
    saved = root / f"state_{t}.pt"
    path = directory / f"seed{s}_{t}.npz"
    with np.load(path, allow_pickle=False) as z:
        if digest(saved) != str(z["sha"]):
            raise ValueError(f"Replay from a different checkpoint: {path}")
        rows = z["ids"] if "ids" in z else np.arange(n)
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or not np.array_equal(
                np.sort(rows), np.arange(n) if len(rows) == n else ids
            )
            or any(
                z[k].shape != rows.shape or not np.isfinite(z[k]).all()
                for k in ("d", "u")
            )
        ):
            raise ValueError(f"Invalid training-chart replay: {path}")
        inv = np.full(n, -1, dtype=np.int32)
        inv[rows] = np.arange(len(rows))
        pred = np.stack([z[k][inv[ids]] for k in ["d", "u"]]).astype(float)
        beta = float(z["beta"])
    val_path = root / f"val_{t}.npz"
    if expected is not None and digest(val_path) != expected:
        raise ValueError(f"Unmatched validation predictions: {val_path}")
    if config is not None:
        import torch

        state = torch.load(saved, map_location="cpu", weights_only=True)
        if (
            state["config"] != config
            or state["seen"] != t
            or not np.isclose(state["log_beta"].exp().item(), beta, rtol=2e-7, atol=0)
            or [state["model"][f"conv{i}.weight"].shape[0] for i in range(1, 4)]
            != config["stem"]
        ):
            raise ValueError(f"Checkpoint and replay metadata differ: {saved}")
    with np.load(val_path, allow_pickle=False) as f:
        hold = np.stack([f[k] for k in ["d", "u"]]).astype(float)
    return pred, hold, beta


def snapshots(folder, directory, manifest, sha, ids, *, baseline=None):
    """Reject mismatched inputs before streaming the raw scores."""
    summary = json.loads((folder / "validation.json").read_text())
    if not summary["complete"] or summary["manifest_sha256"] != sha:
        raise ValueError(f"Missing matched three-seed evaluation: {folder}")
    scores = {}
    for seed in range(3):
        cfg = json.loads((folder / f"seed{seed}/config.json").read_text())
        if protocol(cfg, seed, manifest, sha, baseline=baseline) != summary["protocol"]:
            raise ValueError(f"Unmatched validation protocol: {folder}")
        for step in TIMES:
            expected = summary["seeds"][str(seed)][str(step)]["prediction_sha256"]
            scores[seed, step] = read_snapshot(
                directory,
                seed,
                step,
                manifest["n_train"],
                ids,
                folder=folder,
                config=cfg,
                expected=expected,
            )
    return scores


def channel_support(n):
    with np.load(DATA.parent / "njs300k" / "charts.npz") as z:
        ptr = z["frame_ptr"][: n + 1]
        channels = z["channel"][: ptr[-1]]
        support = np.stack(
            [
                np.bincount(channels[i:j], minlength=128) > 0
                for i, j in zip(ptr, ptr[1:])
            ]
        )
        return dict(
            frames=int(z["length"][:n].sum()),
            events=int(z["events_ptr"][n]),
            covered_boards=support.sum(axis=0).tolist(),
            paths=int(support[:, 120:].any(axis=1).sum()),
        )


def score_pair(data, scores, beta):
    a, b, y, w = data
    d, u = scores
    z = beta * (d[b] - d[a]) / np.sqrt((np.exp(2 * u[a]) + np.exp(2 * u[b])) / 2)
    return (np.sign(z) == (2 * y - 1)).astype(float), np.logaddexp(0, z) - y * z


def metrics(data, scores, beta):
    return dict(
        zip(
            ["acc", "raw_bce"],
            [
                float(np.average(x, weights=data[3]))
                for x in score_pair(data, scores, beta)
            ],
        )
    )


def acc_bootstrap(table, data, deltas, seed):
    """Paired package resampling, fixed original weights, evaluated on checkpoint changes."""
    a, b, _, w = data
    labels, groups = np.unique(table.families, return_inverse=True)
    m = len(labels)
    cells = groups[a] * m + groups[b]
    cnt = (
        np.random.default_rng(seed)
        .multinomial(m, np.full(m, 1 / m), size=2000)
        .astype(float)
    )

    def draw(x):
        mat = np.bincount(cells, weights=x, minlength=m * m).reshape(m, m)
        return np.sum(cnt * (cnt @ mat), axis=1) - (cnt * (cnt - 1)) @ np.diag(mat)

    den = draw(w)
    assert np.all(den > 0)
    return {
        k: np.r_[np.average(x, weights=w), draw(w * x) / den] for k, x in deltas.items()
    }


def interval(draws):
    return {
        k: [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]
        for k, x in draws.items()
    }


def gap_comparison(report, reference, paired):
    """64 minus 96, in percentage points, with both widths on each draw."""
    for key in (
        "seed",
        "train_boards",
        "train_packages",
        "new_accounts",
        "new_records",
        "new_pairs",
    ):
        if report[key] != reference[key]:
            raise ValueError(f"Different replay population: {key}")
    known, new = paired["known"], paired["new"]
    gap = {k: known[k] - new[k] for k in known}
    out = {}
    for t in map(str, TIMES):
        cur, base = report["times"][t], reference["times"][t]
        if cur["plan_counts"] != base["plan_counts"]:
            raise ValueError(f"Unmatched plans at {t}")
        for name in ("known", "new"):
            key = name + "_ensemble_acc"
            if not np.isclose(
                paired[name][t][0], cur[key] - base[key], rtol=0, atol=1e-12
            ):
                raise ValueError(f"Stale baseline at {t}: {key}")
        out[t] = interval(
            {
                "known": 100 * known[t],
                "new": 100 * new[t],
                "known_minus_new": 100 * gap[t],
            }
        )
    out["gap_change_300k_minus_200k"] = interval(
        {"gap": 100 * (gap["300000"] - gap["200000"])}
    )["gap"]
    return out


def run(dump, directory, *, stem64=False):
    train = bs.load_pairs(DATA, "train")
    worker = DATA.parent / "njs300k"
    manifest, _, val = validate_data(worker, DATA)
    sha = digest(worker / "manifest.json")
    if digest(DATA / "train.npz") != manifest["train_sha256"]:
        raise ValueError("Unmatched training split")
    n = len(train.boards)
    ids = replay_ids(n)
    folder = STEM64 if stem64 else RUN
    loaded = snapshots(
        folder, directory, manifest, sha, ids, baseline=RUN if stem64 else None
    )
    if stem64:
        control_inputs = snapshots(RUN, RUN / "frozen_subset", manifest, sha, ids)
        reference = json.loads((RUN / "overfit.json").read_text())
    # Recover held-out players' scores on these *training* charts. Check the
    # entire train split against the original before taking the subset.
    fit_ids, _, fresh, counts, fresh_ids = development_rows(dump, train)
    print(
        "Matched original train data. New accounts on train charts", counts, flush=True
    )
    seen, new = filtered(train, ids), filtered(fresh, ids)

    def accounts(table, period_ids):
        retained = np.add.reduceat(np.isin(table.index, ids), table.offsets[:-1]) >= 2
        return len(np.unique(period_ids[retained]))

    known, unseen = pair_table(new), pair_table(val)
    fit = compress(len(ids), *pair_table(seen))
    oracle, _ = fitted(len(ids), fit)
    ref = oracle["du"]
    report = dict(
        seed=SEED,
        train_boards=len(ids),
        train_packages=len(np.unique(new.families)),
        channel_support=channel_support(n),
        fit_accounts=accounts(train, fit_ids),
        new_accounts=accounts(fresh, fresh_ids),
        full_new_accounts=counts,
        fit_records=len(seen.acc),
        new_records=len(new.acc),
        new_periods=len(new.offsets) - 1,
        new_pairs=len(known[0]),
        seen_oracle_acc=metrics(known, ref, 1)["acc"],
        times={},
    )
    plans = []
    remap = np.full(n, -1, dtype=np.int32)
    remap[ids] = np.arange(len(ids))
    for s in range(3):
        with np.load(worker / f"draws_{s}.npz") as z:
            i, j, y = remap[z["i"]], remap[z["j"]], z["y"]
            pos = np.flatnonzero((i >= 0) & (j >= 0))
            plans.append(
                (pos, (i[pos], j[pos], y[pos].astype(float), np.ones(len(pos))))
            )
    deltas = {"known": {}, "new": {}}
    for t in TIMES:
        rows, all_p, all_v = [], [], []
        for s in range(3):
            p, v, beta = loaded[s, t]
            per_draw, fixed, late = [], [], []
            for pos, plan in plans:
                per_draw.append(metrics(tuple(x[pos < t] for x in plan), p, beta))
                fixed.append(metrics(tuple(x[pos < TIMES[0]] for x in plan), p, beta))
                late.append(metrics(tuple(x[pos >= TIMES[0]] for x in plan), p, beta))

            def control(group):
                return {
                    k: float(np.mean([r[k] for j, r in enumerate(group) if j != s]))
                    for k in ("acc", "raw_bce")
                }

            rows.append(
                dict(
                    seed=s,
                    training=per_draw[s],
                    other_plans=control(per_draw),
                    first=fixed[s],
                    other_first=control(fixed),
                    late=late[s],
                    other_late=control(late),
                    known=metrics(known, p, beta),
                    new=metrics(unseen, v, beta),
                )
            )
            all_p.append(p)
            all_v.append(v)
        means = {
            name: {
                k: np.mean([row[name][k] for row in rows]) for k in ("acc", "raw_bce")
            }
            for name in [
                "training",
                "other_plans",
                "first",
                "other_first",
                "late",
                "other_late",
                "known",
                "new",
            ]
        }
        result = dict(
            seeds=rows,
            mean=means,
            plan_counts=[int((pos < t).sum()) for pos, _ in plans],
        )
        for name, data, vs in [("known", known, all_p), ("new", unseen, all_v)]:
            ens = score_pair(data, np.mean(vs, axis=0), 1)[0]
            mean = np.mean([score_pair(data, x, 1)[0] for x in vs], axis=0)
            result[name + "_ensemble_acc"] = float(np.average(ens, weights=data[3]))
            if stem64:
                axis = 0 if name == "known" else 1
                base = np.mean([control_inputs[s, t][axis] for s in range(3)], axis=0)
                deltas[name][str(t)] = ens - score_pair(data, base, 1)[0]
            for key, x in [("ensemble", ens), ("mean", mean)]:
                if t == TIMES[0]:
                    deltas[name][key] = -x
                else:
                    deltas[name][key] += x
        report["times"][str(t)] = result
    assert not set(new.families) & set(val.families)
    # Keep the original validation resampling sequence. The training pool is
    # disjoint and drawn independently. Both snapshots use identical weights.
    train_draws = acc_bootstrap(new, known, deltas["known"], SEED)
    val_draws = acc_bootstrap(val, unseen, deltas["new"], 20261227)
    if stem64:
        paired = {
            "known": {str(t): train_draws.pop(str(t)) for t in TIMES},
            "new": {str(t): val_draws.pop(str(t)) for t in TIMES},
        }
        report["stem64_minus_stem96_ensemble_pp"] = gap_comparison(
            report, reference, paired
        )
    report["change_known"] = interval(train_draws)
    report["change_new"] = interval(val_draws)
    report["change_known_minus_new"] = interval(
        {k: x - val_draws[k] for k, x in train_draws.items()}
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump", type=Path)
    p.add_argument(
        "directory", type=Path, nargs="?", help="Override the replay directory"
    )
    p.add_argument(
        "--stem64",
        action="store_true",
        help="Score 64/64/96 and compare with the frozen 96/96/96 baseline",
    )
    args = p.parse_args()
    root = STEM64 if args.stem64 else RUN
    folder = args.directory or root / ("replay" if args.stem64 else "frozen_subset")
    report = run(args.dump, folder, stem64=args.stem64)
    out = json.dumps(report, indent=2, allow_nan=False)
    (root / "overfit.json").write_text(out + "\n")
    print(out)
