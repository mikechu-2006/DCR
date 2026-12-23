"""E3. Linear probes of frozen features, paired on real onset tokens.

The original Old90 evaluation grid rounds ms to the nearest even-tie 10 ms
frame, then divides frame indices by two. All temporal labels use this 20 ms
grid. Counts are numbers of keys, excluding the anchor token. No score, player,
or model prediction is used in sampling, feature scaling, or label construction.
"""
import numpy as np


LAYERS = ("h0", "h2", "h4", "h6", "hA", "h9", "h12")
WINDOWS = {10: "count_200ms", 50: "count_1s", 250: "count_5s",
           500: "count_10s", 1000: "count_20s"}
LOCAL = ("count_200ms", "count_1s", "chord_size", "active_holds")
LONG = ("count_5s", "count_10s", "count_20s", "count_2to20s", "since_rest_ms")


def targets(events, p, length, seed):
    """Return sorted sampled token indices and equally long label arrays.

    Same/other-lane gaps apply to single-key anchors with a previous event in
    the relevant lanes, capped at 1 s. Chords are distinct lanes starting in a
    token, represented by size plus four binary lane indicators. Held notes are
    active on [head,tail), with minimum duration one token. Remaining time is
    to the latest active tail on occupied tokens. A rest is >=500 ms between
    the last occupied endpoint (including releases) and the next onset. The
    clock starts on that next onset and is capped at 20 s. Absence of a rest
    within the preceding 20 s therefore has a defined value. Only anchors
    with 20 s of chart history and 1.5 s to the end qualify.
    """
    starts, lanes, ends = np.asarray(events, dtype=np.int64).T
    width = (int(length) + 1) // 2
    tok = np.rint(starts / 10.).astype(np.int64) // 2
    if not (len(tok) and np.all((0 <= lanes) & (lanes < 4))
            and tok.min() >= 0 and tok.max() < width):
        raise ValueError("Invalid chart events")
    counts = np.bincount(tok, minlength=width)
    if not np.array_equal(np.asarray(p)[:width], counts):
        raise ValueError("Expected zero-phase, onset-only Old90 weights")
    on = np.flatnonzero(counts)
    t = on[(on >= on[0] + 1000) & (on + 75 < width)]
    if len(t) > 96:
        t = np.sort(np.random.default_rng(int(seed)).choice(t, size=96, replace=False))
    cumulative = np.r_[0, counts.cumsum()]
    labels = {key: cumulative[t] - cumulative[t - dt] for dt, key in WINDOWS.items()}
    # Excludes both the immediate neighborhood and h6's entire receptive field.
    labels["count_2to20s"] = cumulative[t - 100] - cumulative[t - 1000]

    down = np.zeros((width, 4), dtype=bool)
    down[tok, lanes] = True
    labels["chord_size"] = down[t].sum(axis=1)
    for lane in range(4):
        labels[f"lane_{lane}"] = down[t, lane]
    # Strictly previous token. Ignore simultaneous presses and absent histories.
    prev = np.maximum.accumulate(np.where(down, np.arange(width)[:, None], -1), axis=0)[t-1]
    for key, mask in (("same_gap_ms", down[t]), ("other_gap_ms", ~down[t])):
        last = np.where(mask, prev, -1).max(axis=1)
        ok = (labels["chord_size"] == 1) & (last >= 0)
        labels[key] = np.where(ok, np.minimum(t-last, 50)*20, np.nan)

    hold = ends >= 0
    tail = np.maximum(tok[hold] + 1, np.rint(ends[hold] / 10.).astype(np.int64) // 2)
    latest = np.zeros(width, dtype=np.int64)
    np.maximum.at(latest, tok[hold], tail)
    latest = np.maximum.accumulate(latest)
    labels["active_holds"] = (np.searchsorted(np.sort(tok[hold]), t, side="right")
                              - np.searchsorted(np.sort(tail), t, side="right"))
    labels["remaining_hold_ms"] = np.where(latest[t] > t, (latest[t]-t)*20, np.nan)
    prev_end = np.maximum(on[:-1], latest[on[:-1]])
    rests = np.r_[on[0], on[1:][on[1:] - prev_end >= 25]]
    last_rest = rests[np.searchsorted(rests, t, side="right") - 1]
    labels["since_rest_ms"] = np.minimum(t-last_rest, 1000)*20
    return t, {k: v.astype(np.float64) for k, v in labels.items()}


def _fit(x, xv, y, yv, keys):
    """Intercept plus ridge on standardized predictors, grouped by target mask."""
    scores, groups = {}, {}
    for k in keys:
        a, b = np.isfinite(y[k]), np.isfinite(yv[k])
        groups.setdefault((a.tobytes(), b.tobytes()), []).append(k)
    for subset in groups.values():
        a, b = np.isfinite(y[subset[0]]), np.isfinite(yv[subset[0]])
        if min(a.sum(), b.sum()) < 2:
            raise ValueError(f"Too few examples for {subset}")
        u = x[a].astype(np.float64)
        mu, sd = u.mean(0), u.std(0).clip(min=1e-8)
        u = (u - mu) / sd
        v = (xv[b] - mu) / sd
        gt = np.column_stack([y[k][a] for k in subset])
        truth = np.column_stack([yv[k][b] for k in subset])
        bias = gt.mean(axis=0)
        w = np.linalg.solve(u.T @ u + len(u)*.001*np.eye(u.shape[1]), u.T @ (gt-bias))
        mse = np.square(v @ w + bias - truth).mean(0)
        var = truth.var(0)
        for k, loss, variance in zip(subset, mse, var):
            scores[k] = dict(r2=float(1-loss/variance) if variance > 0 else None,
                             rmse=float(np.sqrt(loss)), n_train=len(u), n_val=len(v))
    return scores


def decode(train, val):
    """Fit only on train charts, report held-out token-level R² and RMSE."""
    y, yv = train["labels"], val["labels"]
    n, m = len(y["chord_size"]), len(yv["chord_size"])
    probes = {}
    for layer in LAYERS:
        x, xv = np.asarray(train[layer]), np.asarray(val[layer])
        if x.shape != (n, 96) or xv.shape != (m, 96) or not (
                np.isfinite(x).all() and np.isfinite(xv).all()):
            raise ValueError(f"Invalid features: {layer}")
        probes[layer] = _fit(x, xv, y, yv, y.keys())
    probes["local_counts"] = _fit(np.column_stack([y[k] for k in LOCAL]),
                                  np.column_stack([yv[k] for k in LOCAL]), y, yv, LONG)
    return dict(n_train=n, n_val=m, probes=probes)
