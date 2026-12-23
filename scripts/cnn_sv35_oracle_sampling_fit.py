"""Rebuild only the five train-only d,u Oracle tables for sampling diagnostics."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_player_oracle as po

ROOT = po.p4.RUN_DIR / "oracle_sampling"


def metadata(protocol):
    manifest = po.combo.MANIFEST if protocol == "combo92" else po.p4.SPLIT_INFO
    if protocol == "a995_c":
        manifest = po.p4.RUN_DIR / "period/plans/C/plans.json"
    reference = po.ROOT / (protocol + ".json")
    return {
        k: po.combo.train.digest(p)
        for k, p in (
            ("oracle", po.__file__),
            ("reference", reference),
            ("manifest", manifest),
        )
    }


def fit(protocol):
    prev = json.loads((po.ROOT / (protocol + ".json")).read_text())
    a, b, y, w, user, fold, n = po.read(protocol)
    ef = fold[user]
    records = []
    assert prev["rd"] == po.RD and prev["ru"] == po.RU and prev["pairs"] == len(a)
    for f in range(po.K):
        ca = ef == (f + 1) % po.K
        tr = ~(ca | (ef == f))
        edges = tuple(z[tr] for z in (a, b, y, w))
        count = po.support(*edges[:2], user[tr], n)
        ca &= (count[a] > 0) & (count[b] > 0)
        ref = prev["folds"][f]
        assert tr.sum() == ref["fit"] and ca.sum() == ref["cal"]
        d0, _, _ = po.fit_chart(n, edges)
        d, u, diag = po.fit_chart(n, edges, d0)
        x, t = po.oriented(d, u, a[ca], b[ca], y[ca])
        beta, _, _ = po.calibrate(x, t, w[ca], "bt")
        np.testing.assert_allclose(beta, ref["models"]["du_bt"]["params"][0], rtol=1e-7)
        print(protocol, f, diag, beta, flush=True)
        records.append((d, u, count, beta))
        del edges
    d, u, count, beta = map(np.stack, zip(*records))
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        ROOT / (protocol + ".npz"),
        d=d,
        u=u,
        count=count,
        beta=beta,
        **metadata(protocol),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=("a995", "combo92"))
    fit(parser.parse_args().protocol)
