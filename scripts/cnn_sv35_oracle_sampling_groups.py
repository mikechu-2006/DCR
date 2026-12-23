"""Pilot an RMS gradient proposal conditional on the number of eligible pairs per draw."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_sampling as sam

K = sam.po.K
LEVELS = 5
PILOT = 200000
REPLAYS = 3
DRAWS = 100000


def describe(sample, table, ha, moments=None):
    a, b, f, y, grp, i, j = sample
    # For held-out fold f the pilot accounts must be in fold (f+1) mod K.
    if moments is None:
        f = (f - 1) % K
    g, ok, h, z, ai = sam.features(a, b, f, table, ha)
    m = np.bincount(grp)
    first = np.r_[0, np.cumsum(m)[:-1]]
    assert np.array_equal(f[first][grp], f)
    keep = np.bincount(grp, weights=~ok) == 0
    err = expit(z) - y

    def norm2(ga, gb):
        grad = np.bincount(i, weights=ga, minlength=6 * len(m)) + np.bincount(
            j, weights=gb, minlength=6 * len(m)
        )
        return (grad.reshape(-1, 6) ** 2).sum(1) / m**2

    def mean(x):
        return np.bincount(grp, weights=x) / m

    di, ui = sam.info(h, z, ai)
    fold = f[first]
    # Estimate both normalizers on the corresponding pilot accounts only.
    if moments is None:

        def scale_by_fold(v):
            return np.bincount(
                fold[keep], weights=mean(v)[keep], minlength=K
            ) / np.bincount(fold[keep], minlength=K)

        moments = np.stack([scale_by_fold(v) for v in (di, ui)])
    md, mu = moments[:, fold]
    ed = norm2(-err * h, err * h) / md
    eu = norm2(-err * z * ai, -err * z * (1 - ai)) / mu
    joint = sam.raw_scores(di, ui, md[grp], mu[grp])["joint"]
    return moments, dict(
        energy=0.5 * (ed + eu),
        ed=ed,
        eu=eu,
        keep=keep,
        m=m,
        fold=fold,
        z=mean(abs(z)),
        joint=mean(joint),
        gentle=mean(sam.gap.preference(g, "gentle")),
        bins=np.bincount(
            grp * 4 + np.searchsorted(sam.CUTS, g, side="right"), minlength=4 * len(m)
        ).reshape(-1, 4),
    )


def strata(tab):
    # Exclude unsupported groups from the tilt, without excluding them from training.
    for f in range(K):
        for m in np.unique(tab["m"]):
            idx = np.flatnonzero(tab["keep"] & (tab["fold"] == f) & (tab["m"] == m))
            if len(idx):
                yield (int(f), int(m)), idx


def learn(cal, key):
    result = {}
    for cell, ix in strata(cal):
        if len(ix) < 100 * LEVELS:
            continue
        x = cal[key][ix]
        split = np.quantile(x, np.arange(1, LEVELS) / LEVELS)
        bins = np.searchsorted(split, x, side="right")
        count = np.bincount(bins, minlength=LEVELS)
        if np.any(count < 50):
            continue
        rms = np.sqrt(np.bincount(bins, weights=cal["energy"][ix]) / count)
        if rms.min() > 0:
            result[cell] = (split, rms)
    return result


def tilt(features, policy, key):
    ratio = np.ones(len(features["m"]))
    for cell, ix in strata(features):
        if policy is None:
            score = features[key][ix]
        elif cell in policy:
            cuts, rms = policy[cell]
            score = rms[np.searchsorted(cuts, features[key][ix], side="right")]
        else:
            continue
        # Exact conditional mean over this finite pool. No evaluation outcomes needed.
        ratio[ix] = score / score.mean()
    assert np.all(ratio > 0)
    np.testing.assert_allclose(
        np.bincount(features["m"], weights=ratio), np.bincount(features["m"])
    )
    return ratio


def evaluate(tab, r):
    ok = tab["keep"]
    # Only covered groups have an interpretable Oracle energy. Unknown groups have ratio one.
    e = tab["energy"][ok]
    ratios = r[ok]
    mass = (r / tab["m"]) @ tab["bins"]
    appearances = r @ tab["bins"]
    return dict(
        second=float((e / ratios).sum() / e.sum()),
        second_d=float((tab["ed"][ok] / ratios).sum() / tab["ed"][ok].sum()),
        second_u=float((tab["eu"][ok] / ratios).sum() / tab["eu"][ok].sum()),
        min_ratio=r.min(),
        max_ratio=r.max(),
        tilted=float(np.mean(abs(r - 1) > 1e-8)),
        mass=(mass / mass.sum()).tolist(),
        appearance=(appearances / appearances.sum()).tolist(),
    )


def main(protocol):
    edges, rows, table, ha = sam.fetch(protocol)
    del edges

    def pool(seed, n, moments=None):
        return describe(sam.groups(rows, seed, n), table, ha, moments)

    moments, cal = pool(418, PILOT)
    learned = {k: learn(cal, k) for k in ("z", "joint")}
    print("pilot", protocol, len(cal["m"]), flush=True)
    report = dict(
        pilot=PILOT,
        draws=DRAWS,
        levels=LEVELS,
        moments=moments.tolist(),
        policies={},
        replays=[],
    )
    for key, policy in learned.items():
        report["policies"][key] = {
            f"{f}/{m}": dict(split=s.tolist(), rms=r.tolist())
            for (f, m), (s, r) in policy.items()
        }
    del cal
    for seed in range(100, 100 + REPLAYS):
        _, test = pool(seed, DRAWS, moments)
        # Pass no measured directions or gradients to the sampling policy.
        features = {k: test[k] for k in ("keep", "m", "fold", "z", "joint", "gentle")}
        stats = dict(seed=seed, coverage=float(test["keep"].mean()), schemes={})
        full = test["keep"] & (test["m"] == 15)
        stats["full_coverage"] = float(full.mean())
        schemes = stats["schemes"]
        schemes["base"] = evaluate(test, np.ones(len(test["m"])))
        for key in ("gentle", "joint"):
            schemes[key] = evaluate(test, tilt(features, None, key))
        for key, policy in learned.items():
            schemes["rms_" + key] = evaluate(test, tilt(features, policy, key))
        print(
            protocol,
            seed,
            {k: round(v["second"], 5) for k, v in schemes.items()},
            flush=True,
        )
        report["replays"].append(stats)
    (sam.fit.ROOT / (protocol + "_groups.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=["a995", "combo92", "a995_c"])
    main(parser.parse_args().protocol)
