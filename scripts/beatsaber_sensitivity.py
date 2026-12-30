"""Paired validation-family resampling for the frozen Beat Saber direction pilot."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_pairs import load_pairs
from scripts.beatsaber_preflight import blocks


def resample(table, scores, repeats=2000, seed=20261227):
    families, group = np.unique(table.families, return_inverse=True)
    n = len(families)
    # Each cell sums the record weights for a pair of packages. Diagonal
    # entries correspond to charts in a common package, not two copies.
    mass = np.zeros((n, n))
    successes = np.zeros((len(scores), n, n))
    sizes = np.diff(table.offsets)
    for k in np.unique(sizes):
        start = table.offsets[:-1][sizes == k, None]
        i, j = np.triu_indices(k, 1)
        a, b = (start + i).ravel(), (start + j).ravel()
        target = np.sign(table.acc[a] - table.acc[b])
        u, v = table.index[a], table.index[b]
        cells = group[u], group[v]
        weight = 2 / (k - 1)
        np.add.at(mass, cells, weight)
        for row, d in zip(successes, scores.values()):
            np.add.at(row, cells, weight * (np.sign(d[v] - d[u]) == target))
    np.testing.assert_allclose(mass.sum(), len(table.index))
    raw = successes.sum((1, 2)) / mass.sum()
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=repeats)

    def weighted(m):
        return (counts * (counts @ m)).sum(1) - (counts * (counts - 1)) @ np.diag(m)

    denom = weighted(mass)
    if np.any(denom <= 0):
        raise ValueError("An empty resampled pool cannot be evaluated")
    delta = 100 * np.stack(
        [weighted(successes[0] - row) / denom for row in successes[1:]]
    )
    return dict(
        families=n,
        draws=repeats,
        seed=seed,
        acc=dict(zip(scores, raw)),
        H60_minus_reference_pp={
            name: dict(
                point=100 * (raw[0] - raw[i + 1]),
                range95=np.quantile(delta[i], [0.025, 0.975]).tolist(),
            )
            for i, name in enumerate(list(scores)[1:])
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/beatsaber/pilot")
    )
    parser.add_argument("--folder", type=Path, default=Path("runs/beatsaber/seed0/run"))
    parser.add_argument("--step", type=int, default=30000)
    args = parser.parse_args()
    summary = json.loads((args.data / "summary.json").read_text())
    scores = json.loads((args.folder / "validation.json").read_text())
    with args.dump.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != summary["snapshot_sha256"]:
            raise ValueError("Unexpected snapshot")
    table = load_pairs(args.data, "val")
    with zipfile.ZipFile(args.dump) as z, z.open(z.infolist()[0]) as stream:
        predicted = {
            m["Id"]: -m["PredictedAcc"]
            for m in next(blocks(stream))
            if m["ModeName"] == "Standard"
        }
    density = []
    for b in table.boards:
        with np.load(args.data.parent / summary["decoder"][:12] / f"{b}.npz") as z:
            t = z["notes"][:, 0]
            density.append(len(t) / max(float(t[-1] - t[0]), 1.0))
    with np.load(args.folder / f"val_{args.step}.npz") as z:
        results = resample(
            table,
            dict(
                H60=z["d"].astype(float),
                notes_per_second=np.array(density),
                negative_predicted_acc=np.array([predicted[b] for b in table.boards]),
            ),
        )
    expected = dict(H60=scores["H60"][str(args.step)], **scores["references"])
    for name, value in results["acc"].items():
        np.testing.assert_allclose(
            value, expected[name]["acc_record"], atol=1e-10, rtol=0
        )
    text = json.dumps(results, indent=2, allow_nan=False)
    (args.folder / f"sensitivity_{args.step}.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
