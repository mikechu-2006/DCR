"""Find weakly constrained training charts, without fitting any per-chart parameter."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_du_summary as du


def chart_groups(n, ia, ib, y):
    """Edges point toward the harder chart. Ties supply both directions."""
    if np.any((y < 0) | (y > 1) | ~np.isfinite(y)):
        raise ValueError("Invalid pair label")
    src = np.r_[ia[y > 0], ib[y < 1]]
    dst = np.r_[ib[y > 0], ia[y < 1]]
    graph = csr_matrix((np.ones(src.size, dtype=bool), (src, dst)), shape=(n, n))
    _, label = connected_components(graph, directed=True, connection="strong")
    core = label == np.bincount(label).argmax()
    outgoing = np.bincount(src, minlength=n) > 0
    incoming = np.bincount(dst, minlength=n) > 0
    return dict(core=core, isolated=~(incoming | outgoing), only_harder=incoming & ~outgoing,
                only_easier=outgoing & ~incoming, other=~core & incoming & outgoing)


def sampled(seed, ids):
    cfg = du.ext.read(du.ROOT / "extension/50" / str(seed) / "config.json")
    end = cfg["offset"] + cfg["steps"]
    plan = du.p4.training_plan(seed, 600000)[:end]
    manifest = du.p4.manifest()["plans"][str(seed)]
    if (du.ext.plan_digest(plan[:cfg["offset"]]) != manifest["sha256"]
            or du.ext.plan_digest(plan[cfg["offset"]:]) != cfg["plan"]):
        raise ValueError("Wrong training draw")
    index = {k: i for i, k in enumerate(ids)}
    arrays = []
    for keys, a, b, y, w in plan:
        j = np.array([index[k] for k in keys])
        if np.any(np.asarray(w) <= 0):
            raise ValueError("Non-positive weight")
        arrays.append((j[a], j[b], np.asarray(y)))
    ia, ib, y = [np.concatenate(x) for x in zip(*arrays, strict=True)]
    if len(y) != cfg["total_views"]:
        raise ValueError("Mismatched draw count")
    return chart_groups(len(ids), ia, ib, y)


def main():
    out = du.ROOT / "readout"
    ids, pairs, _ = du.training_data()
    full = chart_groups(len(ids), pairs["ia"], pairs["ib"], pairs["y"])
    result = {}
    for seed in du.ext.SEEDS:
        train = sampled(seed, ids)
        row = result[seed] = {}
        reference = {}
        for name, group in (("full", full), ("sampled", train)):
            counts = {k: int(v.sum()) for k, v in group.items()}
            if sum(counts.values()) != len(ids):
                raise ValueError("Unassigned training chart")
            print(seed, name, counts, flush=True)
            row[name] = dict(counts=counts, scores={})
        for arm in du.ARMS:
            folder = (du.ROOT / "extension/50" if arm == "HA" else out / arm) / str(seed)
            f = folder / "train_scores.csv"
            if not (folder / "result.json").exists():
                continue
            if du.ext.sha(f) != du.ext.read(folder / "result.json")["files"][f.name]:
                raise ValueError("Changed chart predictions")
            d = pd.read_csv(f, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
            x = d.loc[ids].score.to_numpy()
            for name, group in (("full", full), ("sampled", train)):
                center = np.median(x[group["core"]])
                if arm == "HA":
                    reference[name] = x - center
                stats = row[name]["scores"][arm] = {}
                for k, mask in {**group, "outside": ~group["core"]}.items():
                    if mask.any():
                        dist = x[mask] - center
                        delta = np.abs(dist) - np.abs(reference[name][mask])
                        stats[k] = dict(median=float(np.median(dist)), abs_max=float(np.max(np.abs(dist))),
                                        abs_mean=float(np.mean(np.abs(dist))), mean_change=float(delta.mean()),
                                        largest_increase=float(delta.max()))
                if name == "sampled":
                    print(seed, arm, {k: round(v["abs_max"], 3) for k, v in stats.items()})
    (out / "connectivity.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
