"""Beat Saber pilot. Preserve the preflight split, export train/val only."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from scripts.beatsaber_preflight import SHA256, blocks

_SPLITS = ("train", "val")
_DTYPE = [("user", "i4"), ("period", "i4"), ("board", "i4"), ("acc", "f8")]


def _partitions(n_users, boards, families):
    """Keep the full snapshot RNG stream even for a small subset of charts."""
    rng = np.random.default_rng(27)

    def partition(n):
        order = rng.permutation(n)
        return np.where(order < int(0.7 * n), 0, np.where(order < int(0.85 * n), 1, 2))

    users = partition(n_users)
    hashes = sorted(set(boards.values()))
    split = dict(zip(hashes, partition(len(hashes))))
    # Union the original packages AND the supplied duplicate clusters.
    parent = {h: h for h in hashes}

    def root(h):
        while h != parent[h]:
            parent[h] = parent[parent[h]]
            h = parent[h]
        return h

    first = {}
    for b, family in families.items():
        h = boards[b]
        a, c = sorted((root(h), root(first.setdefault(family, h))))
        parent[c] = a
    groups = {h: root(h) for h in hashes}
    for h, group in groups.items():
        # Never pull a preflight holdout into training by merging a duplicate.
        split[group] = max(split[group], split[h])
    group = np.array([groups[h] for h in boards.values()])
    sides = np.array(
        [split[groups[h]] if b in families else -1 for b, h in boards.items()]
    )
    return users, sides, group


def _read(dump, families):
    with dump.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Unexpected BeatMapCurveShapes snapshot")
    with zipfile.ZipFile(dump) as z, z.open(z.infolist()[0]) as stream:
        it = blocks(stream)
        boards = {
            m["Id"]: m["Hash"].lower() for m in next(it) if m["ModeName"] == "Standard"
        }
        if (
            not families
            or not families.keys() <= boards.keys()
            or not all(families.values())
        ):
            raise ValueError("Expected a nonempty Standard board to family mapping")
        index = {b: i for i, b in enumerate(boards)}
        accounts, parts = {}, []
        for batch in it:
            rows = []
            for s in batch:
                bid = s["LeaderboardId"]
                if bid not in index or s.get("Modifiers") != "":
                    continue
                acc, t, uid = s.get("Accuracy"), s.get("Timepost"), s.get("PlayerId")
                if not (acc and 0 < acc <= 1 and t and t > 0 and uid):
                    continue
                # Ordinals come from ALL valid Standard records, before filtering.
                user = accounts.setdefault(uid, len(accounts))
                if bid in families:
                    rows.append((user, int(t) // (180 * 86400), index[bid], acc))
            if rows:
                parts.append(np.array(rows, dtype=_DTYPE))
    if not parts:
        raise ValueError("No Standard scores for the available charts")
    return boards, len(accounts), np.concatenate(parts)


def _pack(rows, boards, groups):
    # Sort ascending within user/period/board, keeping only the best observation.
    rows.sort(order=["user", "period", "board", "acc"])
    changed = (np.diff(rows["user"]) != 0) | (np.diff(rows["period"]) != 0)
    if len(rows):
        rows = rows[np.r_[changed | (np.diff(rows["board"]) != 0), True]]
    changed = (np.diff(rows["user"]) != 0) | (np.diff(rows["period"]) != 0)
    sizes = np.diff(np.r_[0, np.flatnonzero(changed) + 1, len(rows)])
    rows = rows[np.repeat(sizes > 1, sizes)]
    sizes = sizes[sizes > 1]
    used, idx = np.unique(rows["board"], return_inverse=True)
    payload = dict(
        boards=np.array(list(boards))[used],
        families=groups[used],
        offsets=np.r_[0, sizes.cumsum()],
        index=idx.astype(np.int32),
        acc=rows["acc"],
    )
    counts = dict(
        accounts=len(np.unique(rows["user"])),
        periods=len(sizes),
        records=len(rows),
        boards=len(used),
        families=len(np.unique(groups[used])),
        pairs=int(np.sum(sizes * (sizes - 1) // 2)),
    )
    return payload, counts


def prepare(dump: Path, families: dict[str, str], out_dir: Path) -> dict:
    """Build development partitions only. No player IDs or timestamps leave memory."""
    boards, n_users, rows = _read(Path(dump), families)
    users, sides, group = _partitions(n_users, boards, families)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    summary = dict(
        snapshot_sha256=SHA256,
        families_sha256=hashlib.sha256(
            json.dumps(families, sort_keys=True).encode()
        ).hexdigest(),
        available_boards=len(families),
        seed=27,
        split_policy="full snapshot, merged groups go to the most held-out split",
    )
    for side, name in enumerate(_SPLITS):
        mask = (users[rows["user"]] == side) & (sides[rows["board"]] == side)
        data, summary[name] = _pack(rows[mask], boards, group)
        if side == 0 and len(data["acc"]):
            summary[name]["median_error"] = float(np.median(1 - data["acc"]))
        np.savez_compressed(out_dir / (name + ".npz"), **data)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _fit(x, y, w):
    """Fit sigmoid slope and free floor on the calibration subset alone."""
    # Scale by weighted RMS so that the slope range is not tied to score units.
    w = w / w.sum()
    scale = np.sqrt(np.sum(w * x**2))
    if not scale:
        return 1.0, 0.0
    x = x / scale

    def objective(par):
        beta, eps = par
        p = expit(beta * x)
        q = eps + (1 - 2 * eps) * p
        r = eps + (1 - 2 * eps) * expit(-beta * x)
        loss = -np.sum(w * (y * np.log(q) + (1 - y) * np.log(r)))
        grad = w * ((1 - y) / r - y / q)
        return loss, np.array(
            [np.sum(grad * (1 - 2 * eps) * p * (1 - p) * x), np.sum(grad * (1 - 2 * p))]
        )

    res = minimize(
        objective,
        [1, 0.01],
        jac=True,
        method="L-BFGS-B",
        bounds=((0, 100), (1e-12, 0.25)),
        options=dict(ftol=1e-12, maxls=50),
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[0] / scale, res.x[1]


def _crossfit(x, y, w, a, b, families):
    # Same shuffled round-robin family folds and seed as cnn_sv35_calibration.
    ids, inv = np.unique(families, return_inverse=True)
    fold = (np.random.default_rng(20261217).permutation(len(ids)) % 5)[inv]
    lo, hi = np.minimum(fold[a], fold[b]), np.maximum(fold[a], fold[b])
    loss = np.full(len(x), np.nan)
    for key in np.unique(lo * 5 + hi):
        i, j = divmod(key, 5)
        keep = (lo != i) & (lo != j) & (hi != i) & (hi != j)
        if not keep.any():
            continue
        ev = (lo == i) & (hi == j)
        beta, eps = _fit(x[keep], y[keep], w[keep])
        z = beta * x[ev]
        p = eps + (1 - 2 * eps) * expit(z)
        q = eps + (1 - 2 * eps) * expit(-z)
        loss[ev] = -y[ev] * np.log(p) - (1 - y[ev]) * np.log(q)
    # A tiny pilot can lack disjoint calibration data. Report coverage honestly.
    valid = np.isfinite(loss)
    nll = float(np.average(loss, weights=w)) if valid.all() else None
    return nll, float(w[valid].sum() / w.sum())


@dataclass
class Pairs:
    split: str
    boards: list[str]
    families: np.ndarray
    offsets: np.ndarray
    index: np.ndarray
    acc: np.ndarray

    def sample(self, rng: np.random.Generator, n: int):
        """Pick a uniform endpoint then a uniform different chart in its period."""
        i = rng.integers(len(self.index), size=n)
        period = np.searchsorted(self.offsets, i, side="right") - 1
        j = rng.integers(self.offsets[period], self.offsets[period + 1] - 1)
        j += j >= i
        y = (np.sign(self.acc[i] - self.acc[j]) + 1) / 2
        return self.index[i], self.index[j], y.astype(np.float32)

    def evaluate(self, d, u):
        """Full record-weighted validation. Group identical pairs before link fits."""
        if self.split != "val":
            raise ValueError("Calibration and evaluation require validation data")
        d, u = np.asarray(d, dtype=float), np.asarray(u, dtype=float)
        n = len(self.boards)
        if any(v.shape != (n,) or not np.isfinite(v).all() for v in (d, u)):
            raise ValueError("Expected finite validation vectors in boards order")
        codes, weights, wins = [], [], []
        rho_sum, rho_records, rho_periods = 0.0, 0, 0
        sizes = np.diff(self.offsets)
        for k in np.unique(sizes):
            ix = self.offsets[:-1][sizes == k, None] + np.arange(k)
            board, acc = self.index[ix], self.acc[ix]
            left, right = np.triu_indices(k, 1)
            codes.append((board[:, left] * n + board[:, right]).ravel())
            weights.append(np.full(codes[-1].size, 2 / (k - 1)))
            wins.append(((1 + np.sign(acc[:, left] - acc[:, right])) / 2).ravel())
            if k >= 10:
                x = rankdata(d[board], axis=1) - (k + 1) / 2
                t = rankdata(-acc, axis=1) - (k + 1) / 2
                den = np.sqrt(np.sum(x**2, axis=1) * np.sum(t**2, axis=1))
                valid = den > 0
                rho_sum += k * np.sum(np.sum(x * t, axis=1)[valid] / den[valid])
                rho_records += int(k * valid.sum())
                rho_periods += int(valid.sum())
        key, inv = np.unique(np.concatenate(codes), return_inverse=True)
        a, b = divmod(key, n)
        weight, labels = np.concatenate(weights), np.concatenate(wins)
        predicted = (1 + np.sign(d[b] - d[a])) / 2
        acc_record = np.average(predicted[inv] == labels, weights=weight)
        w = np.bincount(inv, weights=weight)
        y = np.bincount(inv, weights=weight * labels) / w
        x = (d[b] - d[a]) / np.sqrt((np.exp(2 * u[a]) + np.exp(2 * u[b])) / 2)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite scaled validation margins")
        nll, coverage = _crossfit(x, y, w, a, b, self.families)
        return dict(
            pairs=len(labels),
            records=len(self.index),
            ties=int(np.sum(labels == 0.5)),
            acc_record=float(acc_record),
            nll=nll,
            oof_weight_share=coverage,
            spearman_lw=float(rho_sum / rho_records) if rho_records else None,
            spearman_periods=rho_periods,
        )


def load_pairs(out_dir: Path, split: str) -> Pairs:
    if split not in _SPLITS:
        raise ValueError("The pilot only exposes train and val")
    with np.load(Path(out_dir) / (split + ".npz"), allow_pickle=False) as data:
        arrays = dict(data)
    boards = arrays.pop("boards").tolist()
    if not boards:
        raise ValueError(f"No comparable {split} periods for available charts")
    return Pairs(split=split, boards=boards, **arrays)
