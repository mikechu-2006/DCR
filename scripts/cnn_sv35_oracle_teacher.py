"""Train-only BT targets for the pure CNN transfer study."""

from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_history_train as train  # noqa: E402
from scripts.master_table_fixed180 import pairs  # noqa: E402

ROOT = p4.RUN_DIR / "oracle_cnn"
RIDGE = 0.01


def data():
    rows = p4.load_records("train")
    ids = np.sort(rows.beatmap_id.unique())
    p = pairs(rows, dict(zip(ids, range(len(ids)))))
    used = np.union1d(p["ia"], p["ib"])
    sub = ids[used]
    w = 2.0 / (p["pn"] - 1)
    expected = p4.manifest()["coverage"]["train"]
    if (
        len(w) != expected["pairs"]
        or len(used) != expected["comparable_charts"]
        or abs(w.sum() - expected["comparable_records"]) > 1e-6
    ):
        raise ValueError("Invalid record objective")
    return (
        sub,
        np.searchsorted(used, p["ia"]),
        np.searchsorted(used, p["ib"]),
        p["y"],
        w,
    )


def teacher(n, a, b, y, w):
    graph = coo_matrix(
        (np.r_[w * y, w * (1 - y)], (np.r_[a, b], np.r_[b, a])), shape=(n, n)
    ).tocsr()
    graph.eliminate_zeros()
    _, labels = connected_components(graph, directed=True, connection="strong")
    core = labels == np.bincount(labels).argmax()
    i, j = graph.nonzero()
    keep = core[i] & core[j]
    if (labels[i[~keep]] == labels[j[~keep]]).any():
        raise ValueError("Expected only singleton SCCs outside the main component")
    weight = graph.data
    degree = np.bincount(i, weights=weight, minlength=n) + np.bincount(
        j, weights=weight, minlength=n
    )
    if np.any(degree <= 0):
        raise ValueError("Need comparable charts")
    score = np.zeros(n)
    iters = []
    for on_core in (True, False):
        ix = core if on_core else ~core
        if not ix.any():
            continue
        m = keep if on_core else ~keep
        src, dst, mass = i[m], j[m], weight[m]
        scale = np.sqrt(degree[ix])
        reg = 0.0 if on_core else RIDGE

        def obj(u):
            h = score.copy()
            h[ix] = u / scale
            z = h[src] - h[dst]
            coeff = mass * expit(z)
            grad = np.bincount(src, weights=coeff, minlength=n) - np.bincount(
                dst, weights=coeff, minlength=n
            )
            return mass @ np.logaddexp(0.0, z) + 0.5 * reg * (h[ix] @ h[ix]), (
                grad[ix] + reg * h[ix]
            ) / scale

        result = minimize(
            obj,
            np.zeros(ix.sum()),
            method="L-BFGS-B",
            jac=True,
            options=dict(ftol=1e-15, gtol=1e-9, maxiter=900, maxls=50),
        )
        if not result.success:
            raise ValueError(result.message)
        score[ix] = result.x / scale
        if on_core:
            score[ix] -= np.average(score[ix], weights=degree[ix])
        iters.append(int(result.nit))
    score -= np.average(score, weights=degree)
    z = score[b] - score[a]
    within = core[a] & core[b]
    q = np.where(within, expit(z), y)
    loss = np.logaddexp(0.0, z) - y * z

    def residual(q):
        v = w * (q - y)
        g = (
            np.bincount(b, weights=v, minlength=n)
            - np.bincount(a, weights=v, minlength=n)
        ) / w.sum()
        return float(np.abs(g).sum())

    info = dict(
        core=int(core.sum()),
        separated=int((~within).sum()),
        separated_mass=w[~within].sum() / w.sum(),
        iterations=iters,
        bt_infimum_estimate=w[within] @ loss[within] / w.sum(),
        finite_nll=w @ loss / w.sum(),
        residual_l1=residual(q),
        sample_target_residual_l1=residual(q.astype(np.float32)),
        rms=np.sqrt(np.average(score**2, weights=degree)),
        score_range=[score.min(), score.max()],
        noncore_ridge=RIDGE,
    )
    if not np.isfinite(score).all() or info["residual_l1"] > 1.0e-6:
        raise ValueError(info)
    return score, core, info


def main():
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True, parents=True)
    ids, a, b, y, w = data()
    score, core, info = teacher(len(ids), a, b, y, w)
    out = ROOT / "teacher.csv"
    df = pd.DataFrame(dict(beatmap_id=ids, score=score, core=core.astype(int)))
    train.save_file(out, lambda tmp: df.to_csv(tmp, index=False))
    info.update(
        pairs=len(a),
        charts=len(ids),
        sha256=train.digest(out),
        script=train.digest(__file__),
        train_rows=p4.manifest()["coverage"]["train"]["rows_sha256"],
    )
    train.dump(ROOT / "teacher.json", info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
