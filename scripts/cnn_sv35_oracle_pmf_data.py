"""Compute fine-bin marginal PMFs and reconcile every one against the four-bin audit."""

from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_sampling_groups as replay

sam = replay.sam
ROOT = sam.fit.ROOT
CUTS = np.arange(1, 97) / 8


def pmf(g, weight, reference):
    p = np.bincount(
        np.searchsorted(CUTS, g, side="right"), weights=weight, minlength=len(CUTS) + 1
    )
    assert np.isfinite(p).all() and (p >= 0).all()
    p /= p.sum()
    np.testing.assert_allclose(
        np.add.reduceat(p, [0, 4, 8, 24]), reference, atol=1e-10, rtol=1e-9
    )
    return p


def pairs(edges, table, ha, ref):
    a, b, f, _, w = edges
    g, ok, h, z, ai = sam.features(a, b, f, table, ha)
    out = {}
    for k, r in sam.proposals(g, ok, *sam.info(h, z, ai), ref["moments"]).items():
        out[k] = pmf(g, w * r, ref["policies"][k]["mass"]).tolist()
    return out


def groups(rows, table, ha, ref):
    policies = {
        name: {
            tuple(map(int, key.split("/"))): (
                np.array(val["split"]),
                np.array(val["rms"]),
            )
            for key, val in policy.items()
        }
        for name, policy in ref["policies"].items()
    }
    out = {"appearance": {}, "mass": {}}
    for record in ref["replays"]:
        sample = sam.groups(rows, record["seed"], ref["draws"])
        _, tab = replay.describe(sample, table, ha, np.asarray(ref["moments"]))
        feat = {k: tab[k] for k in ("fold", "m", "keep", "gentle", "joint", "z")}
        a, b, _, _, grp, _, _ = sample
        g = abs(ha[b] - ha[a])
        for k, baseline in record["schemes"].items():
            feature = k.removeprefix("rms_")
            if k == "base":
                r = np.ones(len(tab["m"]))
            else:
                r = replay.tilt(
                    feat, policies[feature] if k.startswith("rms_") else None, feature
                )
            for data, weights in [("appearance", r), ("mass", r / tab["m"])]:
                p = pmf(g, weights[grp], baseline[data])
                out[data].setdefault(k, []).append(p)
    return {
        d: {k: np.mean(p, axis=0).tolist() for k, p in tab.items()}
        for d, tab in out.items()
    }


def main(protocol):
    ref = json.loads((ROOT / (protocol + ".json")).read_text())
    assert ref["metadata"] == sam.fit.metadata(protocol) and ref["cuts"] == [
        0.5,
        1.0,
        3.0,
    ]
    gr = json.loads((ROOT / (protocol + "_groups.json")).read_text())
    edges, rows, table, ha = sam.fetch(protocol)
    result = dict(
        cuts=CUTS.tolist(),
        protocol=protocol,
        n=ref["pairs"],
        draws=gr["draws"],
        replays=len(gr["replays"]),
    )
    result["pair"] = pairs(edges, table, ha, ref)
    del edges
    result.update(groups(rows, table, ha, gr))
    (ROOT / (protocol + "_pmf.json")).write_text(
        json.dumps(result, allow_nan=False) + "\n"
    )
    print(
        protocol,
        "verified",
        result["n"],
        "pairs and",
        result["replays"] * result["draws"],
        "groups",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["combo92", "a995", "a995_c"])
    choice = parser.parse_args().protocol
    for protocol in [choice] if choice else ["combo92", "a995"]:
        main(protocol)
