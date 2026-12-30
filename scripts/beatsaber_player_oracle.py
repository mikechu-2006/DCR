"""Same-chart, disjoint-player diagnostic on the frozen Beat Saber validation boards."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import beatsaber_pairs as bs
from scripts import cnn_sv35_player_oracle as oracle

DATA = Path("data/processed/beatsaber/pilot")
RUN = Path("runs/beatsaber/njs300k")
K = oracle.K


def pack_users(rows, boards, groups, target):
    """Recover one local ordinal per retained period, using the same best-score rule."""
    payload, counts = bs._pack(rows, boards, groups)  # also sorts rows in place
    new = (np.diff(rows["user"]) != 0) | (np.diff(rows["period"]) != 0)
    best = rows[np.r_[new | (np.diff(rows["board"]) != 0), True]]
    start = np.r_[
        0,
        1
        + np.flatnonzero((np.diff(best["user"]) != 0) | (np.diff(best["period"]) != 0)),
    ]
    sizes = np.diff(np.r_[start, len(best)])
    periods = best["user"][start[sizes > 1]]
    np.testing.assert_array_equal(sizes[sizes > 1], np.diff(payload["offsets"]))
    np.testing.assert_array_equal(
        best["acc"][np.repeat(sizes > 1, sizes)], payload["acc"]
    )
    assert len(np.unique(periods)) == counts["accounts"]
    idx = {b: i for i, b in enumerate(target.boards)}
    mapping = np.array([idx[b] for b in payload["boards"]], dtype=np.int32)
    return (
        bs.Pairs(
            "diagnostic",
            target.boards,
            target.families,
            payload["offsets"],
            mapping[payload["index"]],
            payload["acc"],
        ),
        periods,
        counts,
    )


def development_rows(dump, target):
    # Account ordinals use the original full stream. Only retain target boards.
    if target.split not in ("train", "val"):
        raise ValueError("Only development data are eligible")
    families = dict(zip(target.boards, target.families, strict=True))
    boards, n, rows = bs._read(dump, families)
    users, side, groups = bs._partitions(n, boards, families)
    expected = int(target.split == "val")
    assert np.all(side[rows["board"]] == expected)
    assert np.array_equal(groups[side == expected], target.families)

    def subset(k):
        return pack_users(rows[users[rows["user"]] == k], boards, groups, target)

    original, periods, counts = subset(expected)
    for key in ("offsets", "index", "acc"):
        np.testing.assert_array_equal(getattr(original, key), getattr(target, key))
    assert counts == {
        k: v
        for k, v in json.loads((DATA / "summary.json").read_text())[
            target.split
        ].items()
        if k != "median_error"
    }
    extra, extra_periods, extra_counts = subset(1 - expected)
    assert not np.intersect1d(periods, extra_periods).size
    return periods, counts, extra, extra_counts, extra_periods


def edges(table):
    sizes = np.diff(table.offsets)
    for k in np.unique(sizes):
        periods = np.flatnonzero(sizes == k)
        offsets = table.offsets[periods, None]
        l, r = np.triu_indices(k, 1)
        i, j = (offsets + l).ravel(), (offsets + r).ravel()
        yield (
            table.index[i],
            table.index[j],
            (1 + np.sign(table.acc[i] - table.acc[j])) / 2,
            np.full(len(i), 2 / (k - 1)),
            np.repeat(periods, len(l)),
        )


def compress(n, a, b, y, w):
    # These totals are sufficient for the Bradley-Terry likelihood and its gradient.
    assert (a < b).all()
    code = a * n + b
    total = np.bincount(code, weights=w, minlength=n * n)
    win = np.bincount(code, weights=w * y, minlength=n * n)
    ix = np.flatnonzero(total)
    return ix // n, ix % n, win[ix] / total[ix], total[ix]


def fitted(n, data):
    d, u, diag = oracle.fit_chart(n, data)
    d2, u2, diag2 = oracle.fit_chart(n, data, d)
    return {"d": (d, u), "du": (d2, u2)}, dict(d=diag, du=diag2)


def rho(table, fold_d):
    num, den, nperiod = 0.0, 0, 0
    sizes = np.diff(table.offsets)
    for k in np.unique(sizes[sizes >= 10]):
        ix = table.offsets[:-1][sizes == k, None] + np.arange(k)
        p = rankdata(fold_d[ix], axis=1) - (k + 1) / 2
        t = rankdata(-table.acc[ix], axis=1) - (k + 1) / 2
        norm = np.sqrt(np.sum(p * p, axis=1) * np.sum(t * t, axis=1))
        valid = np.isfinite(norm) & (norm > 0)
        num += k * np.sum(np.sum(p * t, axis=1)[valid] / norm[valid])
        den += int(k * valid.sum())
        nperiod += int(valid.sum())
    return dict(rho=float(num / den), periods=nperiod, records=den)


def baselines(table):
    saved = json.loads((RUN / "validation.json").read_text())
    vectors = []
    for s in range(3):
        p = RUN / f"seed{s}" / "val_300000.npz"
        assert (
            hashlib.sha256(p.read_bytes()).hexdigest()
            == saved["seeds"][str(s)]["300000"]["prediction_sha256"]
        )
        with np.load(p) as f:
            vectors.append(np.stack([f["d"], f["u"]]).astype(float))
    ext = RUN.parent / "seed0/external/no_reweight/raw.jsonl"
    raw = {r["id"]: r["Stars"] for r in map(json.loads, ext.read_text().splitlines())}
    stars = np.array([raw[b] for b in table.boards])
    return {"H60": np.mean(vectors, axis=0), "Stars": (stars, np.zeros_like(stars))}


def summarize(mask, user, w, pred, models):
    valid, ids = np.unique(user[mask], return_inverse=True)

    def total(values):
        return np.bincount(ids, weights=values[mask])

    mass = total(w)
    report = dict(
        pairs=int(mask.sum()),
        accounts=len(valid),
        weight_share=float(w[mask].sum() / w.sum()),
        metrics={},
        differences={},
    )
    scores = {}
    for name in models:
        scores[name] = np.stack([total(w * x) for x in pred[name]])
        acc, nll = scores[name].sum(axis=1) / mass.sum()
        report["metrics"][name] = dict(acc=acc, nll=nll)
    rng = np.random.default_rng(oracle.SEED)
    draw = rng.choice(len(mass), (2000, len(mass))).astype(np.int32)
    denom = mass[draw].sum(axis=1)
    for left, right in [
        ("d", "H60"),
        ("du", "H60"),
        ("du", "d"),
        ("extra_d", "H60"),
        ("extra_du", "H60"),
        ("extra_du", "extra_d"),
        ("extra_du", "Stars"),
    ]:
        if left not in scores or right not in scores:
            continue
        pair = {}
        for key, diff in zip(["acc", "nll"], scores[left] - scores[right]):
            pair[key] = [
                float(diff.sum() / mass.sum()),
                *np.quantile(diff[draw].sum(axis=1) / denom, [0.025, 0.975]).tolist(),
            ]
        report["differences"][f"{left}-{right}"] = pair
    return report


def run(dump):
    v = bs.load_pairs(DATA, "val")
    n = len(v.boards)
    periods, counts, extra, extra_counts, _ = development_rows(dump, v)
    print(
        "Reproduced validation. Additional disjoint accounts:", extra_counts, flush=True
    )
    accounts, puser = np.unique(periods, return_inverse=True)
    folds = (
        pd.util.hash_pandas_object(
            pd.Series(accounts).astype(str), index=False
        ).to_numpy()
        % K
    ).astype(np.int8)
    a, b, y, w, pid = [np.concatenate(z) for z in zip(*edges(v))]
    user = puser[pid]
    ef = folds[user]
    assert len(y) == counts["pairs"] and np.isclose(w.sum(), counts["records"])
    report = dict(
        validation=counts,
        extra_fit=extra_counts,
        rd=oracle.RD,
        ru=oracle.RU,
        fold_counts=np.bincount(folds).tolist(),
        folds=[],
    )
    fixed = baselines(v)
    ea, eb, ey, ew = [np.concatenate(z) for z in list(zip(*edges(extra)))[:4]]
    assert (
        np.isclose(ew.sum(), extra_counts["records"])
        and len(ey) == extra_counts["pairs"]
    )
    ext_sup = np.bincount(extra.index, minlength=n)
    assert ext_sup.min() > 0
    other, report["extra_fit_diagnostics"] = fitted(n, compress(n, ea, eb, ey, ew))
    fixed.update({"extra_" + k: m for k, m in other.items()})
    del ea, eb, ey, ew
    pred, ds = {}, {}
    level = np.zeros(len(y), dtype=int)
    visits = np.zeros(len(y), dtype=int)
    rf = np.repeat(folds[puser], np.diff(v.offsets))
    record_ok = np.zeros(len(v.index), dtype=bool)
    for f in range(K):
        ev = ef == f
        ca = ef == (f + 1) % K
        tr = ~(ev | ca)
        assert not np.intersect1d(user[ev], user[tr | ca]).size
        sup = oracle.support(a[tr], b[tr], user[tr], n)
        supported = np.minimum(sup[a], sup[b])
        level[ev] = supported[ev]
        record_ok[rf == f] = sup[v.index[rf == f]] > 0
        local, diag = fitted(n, compress(n, a[tr], b[tr], y[tr], w[tr]))
        models = {**fixed, **local}
        fit_cal = ca & (supported > 0)
        meta = dict(
            fold=f,
            fit_accounts=len(np.unique(user[tr])),
            fit_pairs=int(tr.sum()),
            fit_boards=int((sup > 0).sum()),
            support_p50=float(np.median(sup)),
            cal_pairs=int(fit_cal.sum()),
            eval_pairs=int(ev.sum()),
            diag=diag,
            link={},
        )
        report["folds"].append(meta)
        visits[ev] += 1
        for name, (d, u) in models.items():
            z = (d[b] - d[a]) / np.sqrt((np.exp(2 * u[a]) + np.exp(2 * u[b])) / 2)
            beta, eps = bs._fit(z[fit_cal], y[fit_cal], w[fit_cal])
            meta["link"][name] = [float(beta), float(eps)]
            q = eps + (1 - 2 * eps) * expit(beta * z[ev])
            acc, loss = pred.setdefault(name, np.full((2, len(y)), np.nan))
            acc[ev] = (np.sign(z[ev]) + 1) / 2 == y[ev]
            loss[ev] = -y[ev] * np.log(q) - (1 - y[ev]) * np.log1p(-q)
            ds.setdefault(name, np.full(len(v.index), np.nan))[rf == f] = d[
                v.index[rf == f]
            ]
        print("fold", f, "supported boards", meta["fit_boards"], flush=True)
    assert np.all(visits == 1) and all(np.isfinite(x).all() for x in pred.values())
    report["common"] = summarize(level > 0, user, w, pred, models)
    report["dense"] = summarize(level >= 30, user, w, pred, models)
    report["extra_full"] = summarize(np.ones(len(y), bool), user, w, pred, fixed)
    report["common_rho"] = {
        name: rho(v, np.where(record_ok, x, np.nan)) for name, x in ds.items()
    }
    report["extra_full_rho"] = {name: rho(v, ds[name]) for name in fixed}
    expected = json.loads((RUN / "validation.json").read_text())["ensemble"]["300000"]
    assert np.isclose(
        report["extra_full"]["metrics"]["H60"]["acc"],
        expected["acc_record"],
        atol=1e-12,
        rtol=0,
    )
    assert np.isclose(
        report["extra_full_rho"]["H60"]["rho"],
        expected["spearman_lw"],
        atol=1e-12,
        rtol=0,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    args = parser.parse_args()
    result = run(args.dump)
    (RUN / "player_oracle.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result["common"], indent=2))
