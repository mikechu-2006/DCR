"""Train-only exposure and sample objective audit for the three archived H60 runs."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4  # noqa: E402
from dcr.cnn_history_train import digest, plan_digest  # noqa: E402

ROOT = p4.RUN_DIR / "seeds"
OUT = ROOT / "coverage"
SEEDS = (0, 1, 2)
STAGES = ("warm", "joint", "total", "fresh", "total_fresh", "total_replay")


@dataclass
class Comparisons:
    a: np.ndarray
    b: np.ndarray
    y: np.ndarray
    weight: np.ndarray

    def loss_gradient(self, scores):
        """Mean BT objective and gradient w.r.t. chart scores, before optimizer transforms."""
        z = scores[self.b] - scores[self.a]
        mass = self.weight.sum()
        loss = np.dot(self.weight, np.logaddexp(0, z) - self.y * z) / mass
        v = self.weight * (expit(z) - self.y) / mass
        grad = np.bincount(self.b, weights=v, minlength=len(scores)) - np.bincount(
            self.a, weights=v, minlength=len(scores)
        )
        return float(loss), grad


@dataclass
class Exposure:
    keys: dict
    train: Comparisons
    draws: int
    occurrences: int
    steps: int


class TrainingSet:
    """Sorted record index. Every integer pair ID is unique to one player-period."""

    def __init__(self, rows):
        if (
            not rows.split.eq("train").all()
            or rows.duplicated(["player_id", "beatmap_id"]).any()
        ):
            raise ValueError("Expected unique train period/chart records")
        rows = rows.sort_values(["player_id", "beatmap_id"])
        self.all_charts = np.unique(rows.beatmap_id)
        rows = rows[rows.groupby("player_id").player_id.transform("size") > 1]
        self.chart_ids, self.chart = np.unique(rows.beatmap_id, return_inverse=True)
        self.loss = rows.loss.to_numpy(np.float64)
        self.sizes = rows.groupby("player_id").size().to_numpy()
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.account = rows.player_id_base.to_numpy()[self.starts]
        self.period = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.counts = self.sizes * (self.sizes - 1) // 2
        self.first = np.cumsum(self.counts) - self.counts
        # Enumerate ordered-by-position upper triangles once, independent of the sampler.
        local = {n: np.triu_indices(n, 1) for n in np.unique(self.sizes)}
        a, b = [
            np.concatenate(
                [offset + local[n][i] for offset, n in zip(self.starts, self.sizes)]
            ).astype(np.int32)
            for i in (0, 1)
        ]
        self.left, self.right = a, b
        self.full = Comparisons(
            self.chart[a],
            self.chart[b],
            (np.sign(self.loss[b] - self.loss[a]) + 1) / 2,
            np.repeat(2.0 / (self.sizes - 1), self.counts),
        )
        np.testing.assert_allclose(self.full.weight.sum(), len(self.chart))
        self.denom = dict(
            account=len(np.unique(self.account)),
            period=len(self.sizes),
            record=len(self.chart),
            chart=len(self.chart_ids),
            pair=len(a),
            chart_pair=len(np.unique(self.chart_key(self.full.a, self.full.b))),
        )

    def chart_key(self, a, b):
        return np.minimum(a, b) * len(self.chart_ids) + np.maximum(a, b)

    def pair_key(self, a, b):
        if np.any(self.period[a] != self.period[b]) or np.any(a == b):
            raise ValueError("Expected distinct records from one player-period")
        p = self.period[a]
        i, j = np.minimum(a, b) - self.starts[p], np.maximum(a, b) - self.starts[p]
        return self.first[p] + i * (2 * self.sizes[p] - i - 1) // 2 + j - i - 1

    def trace(self, plan, seed):
        """Replay period + row identities omitted in the archived chart-level batch."""
        rng = np.random.default_rng(seed)
        prob = self.sizes / self.sizes.sum()
        triangles = {k: np.triu_indices(k, 1) for k in range(2, 7)}
        for ids, ia, ib, y, w in plan:
            periods = rng.choice(len(self.sizes), size=4, replace=True, p=prob)
            groups = []
            for p in periods:
                k = min(6, self.sizes[p])
                r = self.starts[p] + rng.choice(self.sizes[p], size=k, replace=False)
                i, j = triangles[k]
                groups.append(
                    (r, r[i], r[j], np.full(len(i), 0.25 / len(i), dtype=np.float32))
                )
            records, a, b, weight = [np.concatenate(col) for col in zip(*groups)]
            ci = np.asarray(ids)
            if (
                not np.array_equal(self.chart_ids[self.chart[a]], ci[ia])
                or not np.array_equal(self.chart_ids[self.chart[b]], ci[ib])
                or not np.array_equal(y, (np.sign(self.loss[b] - self.loss[a]) + 1) / 2)
                or not np.array_equal(w, weight)
            ):
                raise ValueError("Replayed records do not reproduce locked comparisons")
            yield periods, records, a, b, w

    def stage(self, trace):
        p, r, a, b, w = (np.concatenate(v) for v in zip(*trace))
        index = self.pair_key(a, b)
        sampled = Comparisons(
            self.full.a[index], self.full.b[index], self.full.y[index], w.astype(float)
        )
        keys = dict(
            account=self.account[p],
            period=p,
            record=r,
            chart=self.chart[r],
            pair=index,
            chart_pair=self.chart_key(sampled.a, sampled.b),
        )
        unique = {k: np.unique(v) for k, v in keys.items()}
        np.testing.assert_allclose(sampled.weight.sum(), len(trace), rtol=1e-7)
        return Exposure(unique, sampled, len(p), len(r), len(trace))

    def expected(self, draws):
        """Fixed number of independent period draws, ignoring budget stopping."""
        n = self.sizes
        k = np.minimum(n, 6)
        nrec = n.sum()
        rec = -np.expm1(draws * np.log1p(-k / nrec))
        pair = -np.expm1(draws * np.log1p(-k * (k - 1) / (nrec * (n - 1))))
        return dict(
            record=float(np.average(rec, weights=n)),
            pair=float(np.average(pair, weights=self.counts)),
            pair_mass=float(np.average(pair, weights=n)),
        )


def reconstruct(data):
    info = p4.manifest()
    expected = info["coverage"]["train"]
    for k, v in data.denom.items():
        field = {"pair": "pairs", "period": "comparable_segments"}.get(
            k, f"comparable_{k}s"
        )
        if k != "chart_pair" and v != expected[field]:
            raise ValueError(f"Unexpected train denominator {k}")
    stages = {key: {} for key in STAGES}
    extensions = {}
    for seed in SEEDS:
        cfg = info["plans"][str(seed)]
        start, end = cfg["warm"][0], cfg["end"][0]
        stop = 2 * end - start
        plan = p4.training_plan(seed, budget=600000)[:stop]
        if len(plan) != stop:
            raise ValueError("Short extension")
        sha = plan_digest(plan[:end])
        for rel, key in (("S/warm", "warm"), ("H60", "end")):
            path = p4.RUN_DIR / "length" / str(seed) / rel / "config.json"
            archived = json.loads(path.read_text())
            if (
                sha != cfg["sha256"]
                or sha != archived["schedule_sha256"]
                or [archived["steps"], archived["views"]] != cfg[key]
            ):
                raise ValueError(f"Archived schedule mismatch {path}")
        extensions[seed] = {}
        for arm, extra in (("fresh", plan[end:]), ("replay", plan[start:end])):
            extensions[seed][arm] = plan_digest(extra)
            path = ROOT / str(seed) / arm / "result.json"
            if (
                path.exists()
                and json.loads(path.read_text())["config"]["sha"]
                != extensions[seed][arm]
            ):
                raise ValueError(f"Mismatched extension {path}")
        trace = list(data.trace(plan, seed))
        for key, part in zip(
            STAGES,
            (
                trace[:start],
                trace[start:end],
                trace[:end],
                trace[end:],
                trace,
                trace[:end] + trace[start:end],
            ),
            strict=True,
        ):
            stages[key][seed] = data.stage(part)
        print("Replayed", seed, end, sha[:12], "extension", stop - end, flush=True)
        del trace, plan
    return stages, extensions


def mass(data, k, ids):
    if k == "pair":
        return float(data.full.weight[ids].sum() / len(data.chart))
    if k == "chart":
        return float(np.bincount(data.chart)[ids].sum() / len(data.chart))
    return float(len(ids) / data.denom[k])


def one_observation(data, unique_pairs):
    """One distinct record pair per chart pair; literal repeats do not add votes."""
    a, b = data.full.a[unique_pairs], data.full.b[unique_pairs]
    if not (a < b).all():
        raise ValueError("Expected canonical chart orientation")
    keys, first, counts = np.unique(
        data.chart_key(a, b), return_index=True, return_counts=True
    )
    keep = counts == 1
    return keys[keep], unique_pairs[first[keep]]


def conflicts(data, stage, samples):
    unique = {s: one_observation(data, e.keys["pair"]) for s, e in samples.items()}
    rows = []
    for i, j in combinations(samples, 2):
        left, a = unique[i]
        right, b = unique[j]
        _, u, v = np.intersect1d(left, right, assume_unique=True, return_indices=True)
        p, q = a[u], b[v]
        account_p, account_q = (data.account[data.period[data.left[r]]] for r in (p, q))
        y, z = data.full.y[p], data.full.y[q]
        mask = (account_p != account_q) & (y != 0.5) & (z != 0.5)
        opp = int((y[mask] != z[mask]).sum())
        rows.append(
            dict(
                stage=stage,
                i=i,
                j=j,
                one_each=len(u),
                distinct_untied=int(mask.sum()),
                opposite=opp,
                fraction=opp / mask.sum() if mask.any() else None,
            )
        )
    return rows


def coverage(data, stages):
    counts, overlaps, unions, forecast = [], [], [], []
    for stage, samples in stages.items():
        for s, e in samples.items():
            row = dict(
                stage=stage,
                seed=s,
                steps=e.steps,
                draws=e.draws,
                record_picks=e.occurrences,
                views=len(e.train.y),
            )
            row.update({k: len(x) for k, x in e.keys.items()})
            row.update(
                {k + "_mass": mass(data, k, e.keys[k]) for k in ("chart", "pair")}
            )
            counts.append(row)
        for k, n in data.denom.items():
            all_keys = [e.keys[k] for e in samples.values()]
            union, frequencies = np.unique(np.concatenate(all_keys), return_counts=True)
            common = union[frequencies == len(samples)]
            unions.append(
                dict(
                    stage=stage,
                    key=k,
                    total=n,
                    union=len(union),
                    all_three=len(common),
                    one_seed=int((frequencies == 1).sum()),
                    union_mass=mass(data, k, union),
                    all_three_mass=mass(data, k, common),
                )
            )
            for i, j in combinations(samples, 2):
                a, b = samples[i].keys[k], samples[j].keys[k]
                x = np.intersect1d(a, b, assume_unique=True)
                overlaps.append(
                    dict(
                        stage=stage,
                        key=k,
                        i=i,
                        j=j,
                        intersection=len(x),
                        jaccard=len(x) / (len(a) + len(b) - len(x)),
                        share_i=len(x) / len(a),
                        share_j=len(x) / len(b),
                        mass=mass(data, k, x),
                    )
                )
    draws = round(np.mean([e.draws for e in stages["total"].values()]))
    for mult in (1, 2, 3, 5, 10):
        forecast.append(
            dict(
                budget_multiple=mult,
                period_draws=mult * draws,
                **data.expected(mult * draws),
            )
        )
    return dict(
        counts=counts,
        overlaps=overlaps,
        unions=unions,
        expected=forecast,
        conflicts=[
            r
            for stage, samples in stages.items()
            for r in conflicts(data, stage, samples)
        ],
    )


def cosine(x, y):
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return None
    return float(np.dot(x, y) / denom)


def draw_variance(data, vector, full_g, cap=6):
    """Exact trace of the score-gradient covariance of one random period draw.

    Within one period each chart appears once. Expanding the squared derivative
    for each chart gives diagonal terms on two records and off-diagonal terms
    on three records. Inclusion probabilities depend only on the period size.
    """
    if cap < 2:
        raise ValueError("A draw needs at least two scores")
    n = data.sizes
    k = np.minimum(n, cap)
    w = n / n.sum()
    full = data.full
    v = expit(vector[full.b] - vector[full.a]) - full.y
    # The derivative of a pair is -v at its left endpoint and +v at its right.
    g = np.bincount(data.right, weights=v, minlength=len(data.chart)) - np.bincount(
        data.left, weights=v, minlength=len(data.chart)
    )
    diagonal = 2 * np.add.reduceat(v * v, data.first)
    summed = np.add.reduceat(g * g, data.starts)
    # Independently recover the gradient of the full record-weighted objective.
    mean_grad = np.bincount(data.chart, weights=g * (w / data.counts)[data.period])
    np.testing.assert_allclose(mean_grad, full_g, atol=1e-13, rtol=1e-11)
    count = k * (k - 1) // 2
    p2 = count / data.counts
    p3 = p2 * (k - 2) / np.maximum(n - 2, 1)
    moment = (p2 * diagonal + p3 * (summed - diagonal)) / count**2
    conditional_mean_norm_sq = summed / data.counts**2
    between = w @ conditional_mean_norm_sq - full_g @ full_g
    within = w @ (moment - conditional_mean_norm_sq)
    if min(between, within) < -1e-13:
        raise ValueError("Negative variance component")
    total = between + within
    return dict(
        between=between,
        within=within,
        total=total,
        within_share=within / total if total > 0 else None,
        gradient_sq=full_g @ full_g,
    )


def gradient_checks(data, stages, scores):
    """Freeze one score vector, vary only sampled outcomes. All logits have beta=1."""
    matrix, cosines, variance = [], [], []
    for source, vector in scores.items():
        full_loss, full_g = data.full.loss_gradient(vector)
        variance.append(dict(source=source, **draw_variance(data, vector, full_g)))
        for stage, items in stages.items():
            g = {}
            for s, e in items.items():
                loss, g[s] = e.train.loss_gradient(vector)
                matrix.append(
                    dict(
                        source=source,
                        stage=stage,
                        sample=s,
                        nll=loss,
                        full_nll=full_loss,
                        norm=np.linalg.norm(g[s]),
                        full_norm=np.linalg.norm(full_g),
                        cos_full=cosine(g[s], full_g),
                        error_norm=np.linalg.norm(g[s] - full_g),
                    )
                )
            for i, j in combinations(g, 2):
                cosines.append(
                    dict(
                        source=source,
                        stage=stage,
                        i=i,
                        j=j,
                        cos=cosine(g[i], g[j]),
                        cos_error=cosine(g[i] - full_g, g[j] - full_g),
                    )
                )
    return dict(scores=matrix, gradients=cosines, variance=variance)


def schedule_contrast(rows):
    """Compare own vs other draws, balancing each model and plan equally."""
    df = pd.DataFrame(rows)
    result = []
    for stage, block in df.groupby("stage"):
        matrix = block.pivot(index="source", columns="sample", values="nll")
        own, other = [], []
        for i in SEEDS:
            row = matrix.loc[f"H60_{i}"]
            own.append(row[i])
            other.append(row.drop(i).mean())
        result.append(
            dict(
                stage=stage,
                own=np.mean(own),
                other=np.mean(other),
                other_minus_own=np.mean(other) - np.mean(own),
                seed_mean=matrix.loc["H60_mean"].mean(),
                member_mean=matrix.loc[[f"H60_{i}" for i in SEEDS]].values.mean(),
            )
        )
    return result


def baseline_scores(data):
    scores, hashes = {}, {}
    for s in SEEDS:
        path = ROOT / str(s) / "baseline/train_scores.csv"
        row = json.loads((path.parent / "result.json").read_text())
        cfg = row["config"]
        base = p4.RUN_DIR / "length" / str(s) / "H60"
        if (
            cfg["arm"] != "baseline"
            or cfg["seed"] != s
            or cfg["steps"] != 0
            or cfg["checkpoint"] != digest(base / "final.pt")
            or cfg["source"] != p4.manifest()["plans"][str(s)]["sha256"]
            or row["files"][path.name] != digest(path)
        ):
            raise ValueError(f"Unmatched baseline source {path}")
        frame = pd.read_csv(path, float_precision="round_trip").set_index(
            "beatmap_id", verify_integrity=True
        )
        if (
            not np.array_equal(np.sort(frame.index), data.all_charts)
            or not np.isfinite(frame.score).all()
        ):
            raise ValueError(f"Expected all train charts in {path}")
        scores[f"H60_{s}"] = frame.loc[data.chart_ids, "score"].to_numpy(float)
        hashes[str(path.relative_to(ROOT))] = digest(path)
    scores["H60_mean"] = np.mean(list(scores.values()), axis=0)
    return scores, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Also audit the three frozen H60 train score exports",
    )
    args = parser.parse_args()
    data = TrainingSet(p4.load_records("train"))
    stages, extensions = reconstruct(data)
    tables = coverage(data, stages)
    meta = dict(
        protocol=p4.PROTOCOL,
        training=p4.manifest()["coverage"]["train"]["rows_sha256"],
        plans=p4.manifest()["plans"],
        extension_hashes=extensions,
        denominator=data.denom,
        script=digest(__file__),
    )
    scores = {"equal": np.zeros(len(data.chart_ids))}
    if args.baseline:
        frozen, meta["scores"] = baseline_scores(data)
        scores.update(frozen)
    tables.update(gradient_checks(data, stages, scores))
    if args.baseline:
        tables["contrast"] = schedule_contrast(tables["scores"])
    OUT.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(data.denom)
    print(pd.DataFrame(tables["counts"]).to_string(index=False))
    print(pd.DataFrame(tables["scores"]).query("stage=='total'").to_string(index=False))


if __name__ == "__main__":
    main()
