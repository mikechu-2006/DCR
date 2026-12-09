#!/usr/bin/env python3
"""Frozen full-chart readout matrix over (attention radius, pretraining epoch).

For every embedding unit `{radius}/{epoch_tag}` under `--emb-root`, fit the frozen
readout arms

  A    : s = w_A . z                                  (weighted BT, L2, lambda on val)
  B    : s = w_A . z + f(z)                           (512->128->GELU->1 residual)
  BD3  : s = w_A . z + f(z) + h(zg)                   (global-token view)
  BD3z : s = w_A . z + f(z) + h(zmean)                (valid-token mean view)

on that unit's own train split, then save per (radius, epoch, arm, seed) scores,
metrics and MLP head.  Seeds are averaged into a per-unit score ensemble.

Protocol (reused from fit_readout_arms / fit_readout_d3 / fit_core_readout):

* features: z / zmean / zg are each L2-normalised (whiten), then z-scored with the
  train-split statistics of the *same* (radius, epoch) unit; statistics only use
  train charts present in both the split table and the embedding;
* arm A: record-weighted BT pairs, L2 regularisation, lambda selected on val record
  NLL (L-BFGS), beta fitted on val and frozen for test;
* MLP arms: AdamW lr=1e-3 wd=1e-4, 8192 pairs/step, <=40 epochs, val-record early
  stopping (patience 6), grad clip 1.0, cosine LR schedule, last layer zero-init;
* init: one canonical (f, h) state per seed is built once under
  `torch.manual_seed(seed)`.  B clones f; BD3 and BD3z clone the same f and h, so
  every radius / epoch starts from identical weights;
* pair order: train pairs are sampled once with `pair_arrays(cap, seed=0)` on a
  chart set shared by every unit; every training run shuffles them with
  `np.random.default_rng(seed)` (same permutation stream across units, new order
  per readout epoch);
* ensemble: per-seed scores are averaged chart-wise on val/test, beta is fitted on
  the val ensemble and frozen for test.

Input layout (matrix mode):
    DIR/{radius}/{epoch_tag}/emb_{train,val,test}.npz
npz keys: ids(int64), z, zmean, zg (float32 [n, 512]), mass, ntok, n_segments,
manifest_tokens.  If the id sets of the units differ, the intersection is used and
a warning is printed; every unit is re-aligned to that canonical chart order, which
also keeps the pairs identical across units.

Legacy mode (`--legacy-emb-dir`, no radius/epoch level) runs the identical flow on
a single post_v2-style embedding directory, recorded as pseudo radius "legacy" /
epoch "ep00".  `--legacy-check-round1` then compares the resulting test records
with the round-1 numbers (A, B seeds 0/1/2, B ensemble) at `--legacy-tol`.

Output layout (out-dir):
    run_config.json, results.json, init_states.pt, [legacy_check.json]
    {radius}/{epoch}/feature_stats.npz
    {radius}/{epoch}/A/{w_A.npy, metrics.json, scores_val.parquet, scores_test.parquet}
    {radius}/{epoch}/{arm}/s{seed:02d}/{metrics_seed.json, scores_val.parquet,
                                        scores_test.parquet, head.pt}
    {radius}/{epoch}/{arm}/ensemble/{scores_val.parquet, scores_test.parquet,
                                     metrics_ensemble.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402

SPLITS = ("train", "val", "test")
MLP_ARMS = ("B", "BD3", "BD3z", "D3", "D3z")
ALL_ARMS = ("A",) + MLP_ARMS
GKEY = {"B": None, "BD3": "zg", "BD3z": "zmean", "D3": "zg", "D3z": "zmean"}
# D3/D3z are diagnostics on the linear base only (base + h(view), no mean MLP).
NO_F_ARMS = ("D3", "D3z")

LEGACY_RADIUS = "legacy"
LEGACY_EPOCH = "ep00"
ROUND1_REFERENCE = {
    "A_test_record": 0.569997,
    "B_seed_test_record": {0: 0.550386, 1: 0.556072, 2: 0.546383},
    "B_ensemble_test_record": 0.546739,
}


def log(msg: str):
    print(f"[matrix] {msg}", flush=True)


# ------------------------------------------------------------------------------ io


def jsonable(obj):
    """Recursively convert numpy scalars/arrays so json.dumps works."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2) + "\n")


def fmt_units(units) -> str:
    return ", ".join(f"{r}/{e}" for r, e, _ in units)


# ------------------------------------------------------------------------- loading


def whiten(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def stats_fit(z: np.ndarray, used: np.ndarray):
    mu = z[used].mean(axis=0)
    sd = z[used].std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return mu, sd


def load_npz_ids(path: Path) -> np.ndarray:
    with np.load(path) as z:
        if "ids" not in z.files:
            raise SystemExit(f"[matrix] ERROR: {path} has no 'ids' array")
        ids = z["ids"].astype(np.int64)
    if ids.size == 0:
        raise SystemExit(f"[matrix] ERROR: {path} has 0 ids")
    if np.unique(ids).size != ids.size:
        raise SystemExit(f"[matrix] ERROR: duplicate ids in {path}")
    return ids


def load_views(path: Path, need: tuple[str, ...]) -> dict:
    """Load the embedding views required by the requested arms."""
    if not path.is_file():
        raise SystemExit(f"[matrix] ERROR: missing embedding split: {path}")
    with np.load(path) as z:
        files = set(z.files)
        for k in ("ids", "z"):
            if k not in files:
                raise SystemExit(f"[matrix] ERROR: {path} has no '{k}' array")
        for k in need:
            if k not in files:
                raise SystemExit(
                    f"[matrix] ERROR: {path} has no '{k}' array (required by --arms)")
        ids = z["ids"].astype(np.int64)
        out = {"ids": ids}
        for k in ("z",) + tuple(need):
            a = np.asarray(z[k].astype(np.float64))
            if a.ndim != 2:
                raise SystemExit(f"[matrix] ERROR: {path}['{k}'] is not 2-D")
            if a.shape[0] != ids.size:
                raise SystemExit(
                    f"[matrix] ERROR: {path}['{k}'] has {a.shape[0]} rows for {ids.size} ids")
            if not np.isfinite(a).all():
                raise SystemExit(f"[matrix] ERROR: non-finite values in {path}['{k}']")
            out[k] = a
    return out


def validate_required_views(units, need_views: tuple[str, ...]) -> None:
    """Fail fast if an arm's view is missing from any selected unit."""
    for radius, tag, d in units:
        for split in SPLITS:
            path = d / f"emb_{split}.npz"
            with np.load(path) as z:
                missing = [k for k in need_views if k not in z.files]
            if missing:
                raise SystemExit(
                    f"[matrix] ERROR: ({radius}/{tag}) {path} has no {missing} "
                    "array(s) required by --arms")


def npz_feature_dim(path: Path) -> int:
    if not path.is_file():
        raise SystemExit(f"[matrix] ERROR: missing embedding split: {path}")
    with np.load(path) as z:
        if "z" not in z.files:
            raise SystemExit(f"[matrix] ERROR: {path} has no 'z' array")
        return int(z["z"].shape[1])


# -------------------------------------------------------------------- argument util


def parse_int_list(spec: str) -> list[int]:
    vals = [int(x) for x in spec.split(",") if x.strip()]
    if not vals:
        raise SystemExit("[matrix] ERROR: empty integer list")
    return vals


def parse_float_list(spec: str) -> list[float]:
    vals = [float(x) for x in spec.split(",") if x.strip()]
    if not vals:
        raise SystemExit("[matrix] ERROR: empty float list")
    return vals


def parse_arm_list(spec: str) -> list[str]:
    arms = [a.strip() for a in spec.split(",") if a.strip()]
    bad = [a for a in arms if a not in ALL_ARMS]
    if bad:
        raise SystemExit(f"[matrix] ERROR: unknown arms {bad}; choose from {list(ALL_ARMS)}")
    if not arms:
        raise SystemExit("[matrix] ERROR: --arms is empty")
    return arms


def parse_epochs(spec: str, radii: list[str]):
    """Either 'ep01,ep02' (same for all radii) or 'l128:ep01,ep03;l512:ep01'."""
    spec = spec.strip()
    if not spec:
        return None
    if ":" in spec:
        out: dict[str, list[str]] = {}
        for chunk in spec.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            radius, _, tags = chunk.partition(":")
            radius = radius.strip()
            tags = [t.strip() for t in tags.split(",") if t.strip()]
            if not tags:
                raise SystemExit(f"[matrix] ERROR: no epochs for radius '{radius}' in --epochs")
            if radius not in radii:
                raise SystemExit(
                    f"[matrix] ERROR: --epochs mentions radius '{radius}' not in --radii {radii}")
            if radius in out:
                raise SystemExit(f"[matrix] ERROR: radius '{radius}' listed twice in --epochs")
            out[radius] = tags
        missing = [r for r in radii if r not in out]
        if missing:
            raise SystemExit(
                f"[matrix] ERROR: per-radius --epochs spec is missing radii {missing}")
        return out
    tags = [t.strip() for t in spec.split(",") if t.strip()]
    if not tags:
        raise SystemExit("[matrix] ERROR: --epochs is empty")
    return {r: list(tags) for r in radii}


def discover_units(args) -> list[tuple[str, str, Path]]:
    """Return [(radius, epoch_tag, dir)] after checking every required split file."""
    if args.legacy_emb_dir is not None:
        if args.emb_root is not None:
            raise SystemExit("[matrix] ERROR: use either --emb-root or --legacy-emb-dir, not both")
        if args.epochs or args.auto_epochs:
            log("legacy mode: --epochs/--auto-epochs ignored (pseudo radius legacy/ep00)")
        units = [(LEGACY_RADIUS, LEGACY_EPOCH, args.legacy_emb_dir)]
    else:
        if args.emb_root is None:
            raise SystemExit("[matrix] ERROR: one of --emb-root / --legacy-emb-dir is required")
        if not args.emb_root.is_dir():
            raise SystemExit(f"[matrix] ERROR: --emb-root is not a directory: {args.emb_root}")
        radii = list(args.radii)
        if len(set(radii)) != len(radii):
            raise SystemExit(f"[matrix] ERROR: duplicate radii: {radii}")
        if args.auto_epochs:
            if args.epochs:
                raise SystemExit(
                    "[matrix] ERROR: --auto-epochs and --epochs are mutually exclusive")
            per_radius: dict[str, list[str]] = {}
            for radius in radii:
                rdir = args.emb_root / radius
                if not rdir.is_dir():
                    raise SystemExit(f"[matrix] ERROR: missing radius directory: {rdir}")
                tags = sorted(
                    p.name for p in rdir.iterdir()
                    if p.is_dir() and re.fullmatch(r"ep\d+", p.name)
                )
                if not tags:
                    raise SystemExit(f"[matrix] ERROR: no <epNN> directories under {rdir}")
                per_radius[radius] = tags
            common = set(per_radius[radii[0]])
            for radius in radii[1:]:
                common &= set(per_radius[radius])
            if not common:
                raise SystemExit(
                    "[matrix] ERROR: --auto-epochs found no epoch shared by all radii: "
                    + ", ".join(f"{r}={per_radius[r]}" for r in radii))
            tags = sorted(common)
            log(f"--auto-epochs shared epochs: {tags}")
            epoch_tags = {r: list(tags) for r in radii}
        else:
            epoch_tags = parse_epochs(args.epochs, radii)
            if epoch_tags is None:
                raise SystemExit(
                    "[matrix] ERROR: provide --epochs (or --auto-epochs) in matrix mode")
        units = []
        for radius in radii:
            for tag in epoch_tags[radius]:
                units.append((radius, tag, args.emb_root / radius / tag))
    if not units:
        raise SystemExit("[matrix] ERROR: no embedding units selected")
    seen = set()
    for radius, tag, d in units:
        if (radius, tag) in seen:
            raise SystemExit(f"[matrix] ERROR: duplicate unit {radius}/{tag}")
        seen.add((radius, tag))
        if not d.is_dir():
            raise SystemExit(f"[matrix] ERROR: missing unit directory: {d}")
        for split in SPLITS:
            f = d / f"emb_{split}.npz"
            if not f.is_file():
                raise SystemExit(
                    f"[matrix] ERROR: missing embedding split ({radius}/{tag}): {f}")
    return units


# ------------------------------------------------------------ shared chart universe


def build_canonical_ids(units):
    """Per split, intersect the id sets across units and fix a shared chart order.

    The order of the first unit is preserved (filtered to the intersection) and any
    remaining ids are appended sorted.  For a single legacy unit this reproduces the
    original npz order, keeping pair indices identical to round 1.
    """
    ids_by_unit: dict[tuple[str, str, str], np.ndarray] = {}
    for radius, tag, d in units:
        for split in SPLITS:
            ids_by_unit[(radius, tag, split)] = load_npz_ids(d / f"emb_{split}.npz")
    canonical: dict[str, np.ndarray] = {}
    audit: dict[str, dict] = {}
    first_key = (units[0][0], units[0][1])
    for split in SPLITS:
        sets = {(r, e): set(int(x) for x in ids_by_unit[(r, e, split)])
                for r, e, _ in units}
        inter = set.intersection(*sets.values())
        if not inter:
            raise SystemExit(
                f"[matrix] ERROR: split '{split}' has no chart id shared by all units")
        first_ids = ids_by_unit[(first_key[0], first_key[1], split)]
        first_order = [int(x) for x in first_ids if int(x) in inter]
        rest = sorted(inter - set(first_order))
        order = np.asarray(first_order + rest, dtype=np.int64)
        canonical[split] = order
        dropped = {
            f"{r}/{e}": int(len(sets[(r, e)] - inter)) for r, e, _ in units
            if sets[(r, e)] != inter
        }
        audit[split] = {
            "n_shared_charts": int(order.size),
            "per_unit_charts": {f"{r}/{e}": int(len(sets[(r, e)])) for r, e, _ in units},
            "dropped_charts": dropped,
        }
        if dropped:
            log(f"WARN split={split}: embedding id sets differ across units; using their "
                f"intersection ({order.size} charts)")
            for key, n in dropped.items():
                log(f"WARN split={split}: {key} drops {n} charts not shared by every unit")
    return canonical, audit


def build_shared_pairs(split_df: pd.DataFrame, canonical: dict, args) -> dict:
    """Sample train pairs once; val/test use the full pair sets for every unit."""
    pairs, rows = {}, {}
    for split in SPLITS:
        cmap = {int(b): i for i, b in enumerate(canonical[split])}
        sub = split_df[split_df["split"] == split]
        sub = sub[sub["beatmap_id"].astype(int).isin(cmap)].reset_index(drop=True)
        if sub.empty:
            raise SystemExit(
                f"[matrix] ERROR: split table has no '{split}' rows matching the embeddings")
        cap = args.max_pairs if split == "train" else 0
        ia, ib, y, w, pp = pair_arrays(sub, cmap, cap, seed=0)
        pairs[split] = (ia, ib, y, w, pp)
        rows[split] = {
            "n_rows": int(len(sub)),
            "n_charts": int(sub["beatmap_id"].astype(int).nunique()),
            "n_pairs": int(len(y)),
        }
        log(f"{split}: rows={rows[split]['n_rows']} charts={rows[split]['n_charts']} "
            f"pairs={rows[split]['n_pairs']}")
    return {"pairs": pairs, "rows": rows}


def train_used_indices(split_df: pd.DataFrame, canonical: dict) -> np.ndarray:
    """Train charts present in both the split table and the shared embedding set.

    The ids are ordered by first appearance in the split table (the order produced
    by pandas ``Series.unique``); this keeps the train mean/std summation order
    bit-identical to fit_readout_arms, which matters for legacy reproduction.
    """
    cmap = {int(b): i for i, b in enumerate(canonical["train"])}
    sub = split_df[split_df["split"] == "train"]
    bids = sub["beatmap_id"].astype(int).to_numpy()
    uniq, first = np.unique(bids, return_index=True)
    ids = uniq[np.argsort(first, kind="stable")]
    used = [cmap[int(b)] for b in ids if int(b) in cmap]
    if not used:
        raise SystemExit(
            "[matrix] ERROR: no train chart appears in both split table and embeddings")
    return np.asarray(used, dtype=np.int64)


# -------------------------------------------------------------------- feature prep


def prepare_unit_data(unit_dir: Path, canonical: dict, used: np.ndarray,
                      need_views: tuple[str, ...]) -> dict:
    """Load, align, whiten and z-score every view with this unit's train statistics."""
    data: dict[str, dict] = {"z": {}, "zg": {}, "zmean": {}}
    for split in SPLITS:
        views = load_views(unit_dir / f"emb_{split}.npz", need_views)
        ids = views["ids"]
        cmap_in = {int(b): i for i, b in enumerate(ids)}
        missing = [int(b) for b in canonical[split] if int(b) not in cmap_in]
        if missing:  # cannot happen after build_canonical_ids; guard corrupt inputs
            raise SystemExit(
                f"[matrix] ERROR: {unit_dir}/emb_{split}.npz lost {len(missing)} shared ids")
        idx = np.asarray([cmap_in[int(b)] for b in canonical[split]], dtype=np.int64)
        for key in ("z",) + tuple(k for k in need_views if k != "z"):
            a = views[key][idx].astype(np.float64)
            data[key][split] = whiten(a)
        del views

    stats = {}
    for key in ("z",) + tuple(k for k in need_views if k != "z"):
        mu, sd = stats_fit(data[key]["train"], used)
        for split in SPLITS:
            data[key][split] = (data[key][split] - mu) / sd
        stats[key] = (mu, sd)
    return {"data": data, "stats": stats}


# --------------------------------------------------------------------- BT / metric


def fit_bt(Z, ia, ib, y, w, lam: float, base=None, init=None, maxiter: int = 200):
    """Weighted BT NLL with optional fixed per-chart base score and warm start."""
    nc, d = Z.shape
    sw = float(w.sum())
    w = w.astype(np.float64)
    y = y.astype(np.float64)
    b = np.zeros(nc, np.float64) if base is None else np.asarray(base, np.float64)
    theta0 = np.zeros(d, np.float64) if init is None else np.asarray(init, np.float64).copy()

    def f(theta):
        s = Z @ theta + b
        u = s[ib] - s[ia]
        loss = np.logaddexp(0.0, u) - y * u
        r = 1.0 / (1.0 + np.exp(-np.clip(u, -60, 60))) - y
        g = (Z.T @ (np.bincount(ib, weights=w * r, minlength=nc)
                    - np.bincount(ia, weights=w * r, minlength=nc))) / sw
        g += 2.0 * lam * theta
        return float((w * loss).sum() / sw + lam * float(theta @ theta)), g

    from scipy.optimize import minimize
    r = minimize(f, theta0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-10, ftol=1e-14))
    return r.x, float(r.fun)


def eval_scores(x, pairs):
    ia, ib, y, ww, pp = pairs
    beta, _ = fit_beta(x, ia, ib, y, ww)
    return beta, metrics(x, ia, ib, y, ww, pp, beta)


def report(x_val, x_test, pairs) -> dict:
    beta, mv = eval_scores(x_val, pairs["val"])
    ia, ib, y, ww, pp = pairs["test"]
    mt = metrics(x_test, ia, ib, y, ww, pp, beta)
    return {"val": mv, "test": mt, "beta": float(beta)}


def dump_scores(arm_dir: Path, ids: dict, xs: dict) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        pd.DataFrame({
            "beatmap_id": np.asarray(ids[split], dtype=np.int64),
            "x": np.asarray(xs[split], dtype=np.float64),
        }).to_parquet(arm_dir / f"scores_{split}.parquet", index=False)


# ---------------------------------------------------------------------- arm A fit


def fit_arm_a(prep: dict, pairs: dict, args, unit_out: Path, ids: dict):
    Z = prep["data"]["z"]
    tr = pairs["train"]
    best = None
    t0 = time.time()
    for lam in args.lam_grid:
        w_a, fit_loss = fit_bt(Z["train"], tr[0], tr[1], tr[2], tr[3], lam,
                               maxiter=args.maxiter)
        beta, mv = eval_scores(Z["val"] @ w_a, pairs["val"])
        log(f"A lam={lam:g} val_record={mv['record']:.6f} fit_loss={fit_loss:.6f} "
            f"sec={time.time() - t0:.1f}")
        if best is None or mv["record"] < best["val"]["record"]:
            best = {"w": w_a, "lam": lam, "fit_loss": fit_loss, "val": mv, "beta": beta}
    w_a = best["w"]
    x = {split: Z[split] @ w_a for split in SPLITS}
    rep = {"val": best["val"], "test": None, "beta": float(best["beta"])}
    ia, ib, y, ww, pp = pairs["test"]
    rep["test"] = metrics(x["test"], ia, ib, y, ww, pp, rep["beta"])
    out = {
        "val": rep["val"],
        "test": rep["test"],
        "beta": rep["beta"],
        "lam": float(best["lam"]),
        "fit_loss": float(best["fit_loss"]),
        "n_train_pairs": int(len(tr[2])),
        "maxiter": int(args.maxiter),
    }
    arm_dir = unit_out / "A"
    arm_dir.mkdir(parents=True, exist_ok=True)
    np.save(arm_dir / "w_A.npy", w_a)
    write_json(arm_dir / "metrics.json", out)
    dump_scores(arm_dir, ids, {"val": x["val"], "test": x["test"]})
    log(f"A: test_record={out['test']['record']:.6f} beta={out['beta']:.4f} "
        f"lam={out['lam']:g}")
    return w_a, out


# --------------------------------------------------------------------- MLP arms


class MLP(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.l1 = nn.Linear(d, hidden)
        self.l2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, x):
        return self.l2(F.gelu(self.l1(x))).squeeze(-1)


class ResidualArm(nn.Module):
    """f: residual MLP on z; optional h: second MLP on an auxiliary chart view."""

    def __init__(self, dim: int, hidden: int, use_h: bool, use_f: bool = True):
        super().__init__()
        self.f = MLP(dim, hidden) if use_f else None
        self.h = MLP(dim, hidden) if use_h else None

    def forward(self, z, g):
        out = self.f(z) if self.f is not None else 0.0
        if self.h is not None:
            out = out + self.h(g)
        return out


def _branch_state(module: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def build_canonical_states(dim: int, hidden: int, seeds: list[int]):
    """One canonical (f, h) state per seed, shared by B / BD3 / BD3z at every unit."""
    states, per_seed_hash = {}, {}
    for seed in sorted(seeds):
        torch.manual_seed(seed)
        f = MLP(dim, hidden)
        h = MLP(dim, hidden)
        states[seed] = {"f": _branch_state(f), "h": _branch_state(h)}
        digest = hashlib.sha256()
        for branch in ("f", "h"):
            for key in sorted(states[seed][branch]):
                t = states[seed][branch][key]
                digest.update(f"{seed}|{branch}|{key}|{tuple(t.shape)}|".encode())
                digest.update(t.detach().cpu().numpy().tobytes())
        per_seed_hash[seed] = digest.hexdigest()
    top = hashlib.sha256()
    for seed in sorted(seeds):
        top.update(f"seed={seed}|{per_seed_hash[seed]}|".encode())
    return states, top.hexdigest(), per_seed_hash


def make_arm(kind: str, dim: int, hidden: int, states: dict, seed: int, device,
             init_seed: int | None = None) -> ResidualArm:
    """seed names the head; init_seed selects which canonical init it starts from."""
    init_seed = int(seed if init_seed is None else init_seed)
    use_h = GKEY[kind] is not None
    use_f = kind not in NO_F_ARMS
    arm = ResidualArm(dim, hidden, use_h, use_f=use_f)
    state = {}
    if use_f:
        state.update({f"f.{k}": v.clone() for k, v in states[init_seed]["f"].items()})
    if use_h:
        state.update({f"h.{k}": v.clone() for k, v in states[init_seed]["h"].items()})
    arm.load_state_dict(state)
    return arm.to(device)


def score_arm(arm: ResidualArm, Z, G, base, device) -> np.ndarray:
    with torch.no_grad():
        zt = torch.as_tensor(Z, dtype=torch.float32, device=device)
        if G is None:
            out = arm(zt, zt)
        else:
            out = arm(zt, torch.as_tensor(G, dtype=torch.float32, device=device))
        return base + out.cpu().numpy().astype(np.float64)


def train_mlp_arm(arm, tr, va, va_pairs, args, seed, tag) -> dict:
    """Same recipe as fit_readout_arms.train_residual_mlp2 / fit_readout_d3.train."""
    device = torch.device(args.device)
    pair_seed = int(args.fixed_pair_seed) if getattr(args, "fixed_pair_seed", None) is not None else int(seed)
    torch.manual_seed(seed)  # no RNG is consumed by the loop; mirrors the round-1 order
    np.random.seed(pair_seed)

    Ztr = torch.as_tensor(tr["z"], dtype=torch.float32, device=device)
    Gtr = Ztr if tr["g"] is tr["z"] else torch.as_tensor(
        tr["g"], dtype=torch.float32, device=device)
    Zva = torch.as_tensor(va["z"], dtype=torch.float32, device=device)
    Gva = Zva if va["g"] is va["z"] else torch.as_tensor(
        va["g"], dtype=torch.float32, device=device)
    btr = torch.as_tensor(tr["base"], dtype=torch.float32, device=device)
    bva = torch.as_tensor(va["base"], dtype=torch.float32, device=device)
    ia = torch.as_tensor(tr["ia"], dtype=torch.long, device=device)
    ib = torch.as_tensor(tr["ib"], dtype=torch.long, device=device)
    yy = torch.as_tensor(tr["y"], dtype=torch.float32, device=device)
    ww = torch.as_tensor(tr["w"], dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(arm.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(tr["y"])
    spe = max(1, n // args.batch_pairs)
    sched_epochs = int(getattr(args, "sched_epochs", 0) or args.epochs_readout)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, spe * sched_epochs), eta_min=args.lr * 0.05)
    rng = np.random.default_rng(pair_seed)
    sub_n = min(n, 100_000)
    sub_it = torch.as_tensor(np.random.default_rng(0).choice(n, size=sub_n, replace=False),
                             dtype=torch.long, device=device)

    def train_sub_nll():
        with torch.no_grad():
            logit = (btr[ib[sub_it]] + arm(Ztr[ib[sub_it]], Gtr[ib[sub_it]])
                     - btr[ia[sub_it]] - arm(Ztr[ia[sub_it]], Gtr[ia[sub_it]]))
            return float((ww[sub_it] * F.binary_cross_entropy_with_logits(
                logit, yy[sub_it], reduction="none")).sum() / ww[sub_it].sum())

    def val_scores():
        with torch.no_grad():
            return (bva + arm(Zva, Gva)).detach().cpu().numpy().astype(np.float64)

    best = {"rec": float("inf"), "ep": -1, "state": None}
    bad = 0
    loss = 0.0
    step_loss_sum = 0.0
    nstep = 0
    for ep in range(args.epochs_readout):
        perm = rng.permutation(n)
        step_loss_sum = 0.0
        nstep = 0
        for s in range(spe):
            idx = perm[s * args.batch_pairs:(s + 1) * args.batch_pairs]
            it = torch.as_tensor(idx, dtype=torch.long, device=device)
            logit = (btr[ib[it]] + arm(Ztr[ib[it]], Gtr[ib[it]])
                     - btr[ia[it]] - arm(Ztr[ia[it]], Gtr[ia[it]]))
            loss = (ww[it] * F.binary_cross_entropy_with_logits(
                logit, yy[it], reduction="none")).sum() / ww[it].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0)
            opt.step()
            sched.step()
            step_loss_sum += float(loss.detach())
            nstep += 1
        xv = val_scores()
        beta, mv = eval_scores(xv, va_pairs)
        rec = mv["record"]
        log(f"  {tag} ep={ep + 1} lr={float(opt.param_groups[0]['lr']):.3e} "
            f"train_sub_nll={train_sub_nll():.5f} "
            f"train_batch_mean={step_loss_sum / max(1, nstep):.5f} "
            f"last_batch={float(loss.detach()):.5f} "
            f"val_record={rec:.6f} beta={beta:.4f}")
        if rec < best["rec"] - 1e-6:
            best = {"rec": rec, "ep": ep,
                    "state": {k: v.detach().clone() for k, v in arm.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best["state"] is None:
        raise SystemExit(f"[matrix] ERROR: no early-stopping state for {tag}")
    # Export the final-epoch weights separately from the val-best weights: with
    # --patience 99 the loop runs to the last epoch, but the historical code path
    # still restores the val-best state, so "fixed epochs" must not be confused
    # with "final-epoch checkpoint" (see 2026-12-08 review).
    final_state = {k: v.detach().clone() for k, v in arm.state_dict().items()}
    xv_final = val_scores()
    beta_f, mv_f = eval_scores(xv_final, va_pairs)
    arm.load_state_dict(best["state"])
    return {**best, "final_state": final_state,
            "final_ep": int(args.epochs_readout),
            "final_val_record": float(mv_f["record"]), "final_beta": float(beta_f)}


def fit_mlp_arms(prep: dict, pairs: dict, canonical: dict, w_a: np.ndarray, states: dict,
                 args, unit_out: Path, radius: str, epoch: str) -> dict:
    device = torch.device(args.device)
    dim = prep["data"]["z"]["train"].shape[1]
    base = {split: prep["data"]["z"][split] @ w_a for split in SPLITS}
    result = {}
    for kind in MLP_ARMS:
        if kind not in args.arms:
            continue
        gkey = GKEY[kind]
        if gkey is not None and gkey not in prep["data"]:
            raise SystemExit(f"[matrix] ERROR: arm {kind} needs view '{gkey}'")
        arm_dir = unit_out / kind
        arm_dir.mkdir(parents=True, exist_ok=True)
        per_seed, seed_scores = [], []
        for seed in args.seeds:
            init_seed = (int(args.fixed_init_seed)
                         if getattr(args, "fixed_init_seed", None) is not None else int(seed))
            arm = make_arm(kind, dim, args.hidden, states, seed, device,
                           init_seed=init_seed)
            tr = {"z": prep["data"]["z"]["train"],
                  "g": prep["data"][gkey]["train"] if gkey else prep["data"]["z"]["train"],
                  "base": base["train"],
                  "ia": pairs["train"][0], "ib": pairs["train"][1],
                  "y": pairs["train"][2], "w": pairs["train"][3]}
            va = {"z": prep["data"]["z"]["val"],
                  "g": prep["data"][gkey]["val"] if gkey else prep["data"]["z"]["val"],
                  "base": base["val"]}
            best = train_mlp_arm(arm, tr, va, pairs["val"], args, seed,
                                 tag=f"{radius}/{epoch} {kind} seed={seed}")
            xs = {split: score_arm(arm, prep["data"]["z"][split],
                                   prep["data"][gkey][split] if gkey else None,
                                   base[split], device) for split in SPLITS}
            rep = report(xs["val"], xs["test"], pairs)
            meta = {
                "radius": radius,
                "epoch": epoch,
                "arm": kind,
                "seed": int(seed),
                "seed_id": int(seed),
                "init_seed": int(init_seed),
                "pair_seed": int(args.fixed_pair_seed) if getattr(args, "fixed_pair_seed", None) is not None else int(seed),
                "val": rep["val"],
                "test": rep["test"],
                "beta": rep["beta"],
                "beta_val": rep["beta"],
                "best_ep": int(best["ep"] + 1),
                "best_val_record": float(best["rec"]),
                "val_record_best": float(best["rec"]),
                "n_train_pairs": int(len(pairs["train"][2])),
                "hidden": int(args.hidden),
                "lr": float(args.lr),
                "wd": float(args.wd),
                "epochs": int(args.epochs_readout),
                "batch_pairs": int(args.batch_pairs),
                "patience": int(args.patience),
            }
            seed_dir = arm_dir / f"s{seed:02d}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            write_json(seed_dir / "metrics_seed.json", meta)
            dump_scores(seed_dir, canonical, {"val": xs["val"], "test": xs["test"]})
            if getattr(args, "dump_final_epoch", 0) and best.get("final_state") is not None:
                keep = {k: v.detach().clone() for k, v in arm.state_dict().items()}
                arm.load_state_dict(best["final_state"])
                xs_f = {split: score_arm(arm, prep["data"]["z"][split],
                                         prep["data"][gkey][split] if gkey else None,
                                         base[split], device) for split in SPLITS}
                rep_f = report(xs_f["val"], xs_f["test"], pairs)
                fdir = seed_dir / "final"
                fdir.mkdir(parents=True, exist_ok=True)
                write_json(fdir / "metrics_final.json", {
                    "radius": radius, "epoch": epoch, "arm": kind, "seed": int(seed),
                    "epochs": int(args.epochs_readout),
                    "sched_epochs": int(getattr(args, "sched_epochs", 0) or args.epochs_readout),
                    "val": rep_f["val"], "test": rep_f["test"], "beta": rep_f["beta"],
                    "val_record_final": float(best.get("final_val_record", float("nan"))),
                    "best_ep": int(best["ep"] + 1)})
                dump_scores(fdir, canonical, {"val": xs_f["val"], "test": xs_f["test"]})
                torch.save({
                    "state_dict": {k: v.detach().cpu() for k, v in arm.state_dict().items()},
                    "meta": {"radius": radius, "epoch": epoch, "arm": kind,
                             "seed": int(seed), "checkpoint": "final",
                             "epochs": int(args.epochs_readout)}}, fdir / "head.pt")
                arm.load_state_dict(keep)
                log(f"{kind} seed={seed} FINAL ep={args.epochs_readout} "
                    f"val={rep_f['val']['record']:.6f} test={rep_f['test']['record']:.6f} "
                    f"(val-best ep={best['ep'] + 1})")
            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in arm.state_dict().items()},
                "meta": {"radius": radius, "epoch": epoch, "arm": kind,
                         "seed": int(seed), "best_ep": int(best["ep"] + 1)},
            }, seed_dir / "head.pt")
            per_seed.append(meta)
            seed_scores.append(xs)
            log(f"{kind} seed={seed} best_ep={best['ep'] + 1} "
                f"val={rep['val']['record']:.6f} test={rep['test']['record']:.6f} "
                f"beta={rep['beta']:.4f}")

        ens = {split: np.mean([xs[split] for xs in seed_scores], axis=0)
               for split in SPLITS}
        erep = report(ens["val"], ens["test"], pairs)
        ens_meta = {
            "radius": radius,
            "epoch": epoch,
            "arm": kind,
            "seeds": [int(s) for s in args.seeds],
            "n_seeds": len(args.seeds),
            "val": erep["val"],
            "test": erep["test"],
            "beta": erep["beta"],
            "beta_val": erep["beta"],
            "n_train_pairs": int(len(pairs["train"][2])),
        }
        ens_dir = arm_dir / "ensemble"
        ens_dir.mkdir(parents=True, exist_ok=True)
        write_json(ens_dir / "metrics_ensemble.json", ens_meta)
        dump_scores(ens_dir, canonical, {"val": ens["val"], "test": ens["test"]})
        log(f"{kind} ENSEMBLE test={erep['test']['record']:.6f} beta={erep['beta']:.4f}")
        result[kind] = {"seeds": per_seed,
                        "seed_ids": [int(s) for s in args.seeds],
                        "ensemble": ens_meta}
    return result


# --------------------------------------------------------------------- round-1 check


def legacy_round1_check(results: dict, args) -> dict:
    seeds, tol = args.seeds, args.legacy_tol
    unit = results[LEGACY_RADIUS][LEGACY_EPOCH]
    checks = []

    def add(name, got, expected):
        delta = abs(float(got) - float(expected))
        checks.append({"name": name, "expected": float(expected), "got": float(got),
                       "abs_delta": delta, "pass": bool(delta <= tol)})

    add("A_test_record", unit["A"]["ensemble"]["test"]["record"],
        ROUND1_REFERENCE["A_test_record"])
    b = unit.get("B")
    if b is not None:
        per = {int(m["seed"]): m for m in b["seeds"]}
        for seed, ref in ROUND1_REFERENCE["B_seed_test_record"].items():
            if seed in per:
                add(f"B_seed{seed}_test_record", per[seed]["test"]["record"], ref)
            else:
                checks.append({"name": f"B_seed{seed}_test_record", "skipped": True,
                               "reason": f"seed {seed} not in --seeds"})
        if sorted(seeds) == [0, 1, 2]:
            add("B_ensemble_test_record", b["ensemble"]["test"]["record"],
                ROUND1_REFERENCE["B_ensemble_test_record"])
        else:
            checks.append({"name": "B_ensemble_test_record", "skipped": True,
                           "reason": "ensemble reference assumes --seeds 0,1,2"})
    else:
        checks.append({"name": "B_test_records", "skipped": True,
                       "reason": "arm B not in --arms"})
    passed = all(c.get("pass", True) for c in checks)
    note = ("round-1 arms ran with OMP/MKL/OPENBLAS_NUM_THREADS=16; pass --threads 16 "
            "and the same env vars for the closest reproduction")
    return {"mode": "legacy", "tolerance": float(tol), "passed": bool(passed),
            "reference": "docs/full_chart_readout_residual_results.md (round 1)",
            "checks": checks,
            "runtime": {"threads": int(args.threads), "device": str(args.device),
                        "torch": torch.__version__, "numpy": np.__version__,
                        "emb_dir": str(args.legacy_emb_dir),
                        "split_table": str(args.split_table)},
            "note": note}


# ---------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb-root", type=Path, default=None,
                    help="DIR/{radius}/{epoch_tag}/emb_{split}.npz")
    ap.add_argument("--legacy-emb-dir", type=Path, default=None,
                    help="single post_v2-style DIR/emb_{split}.npz (pseudo radius legacy/ep00)")
    ap.add_argument("--radii", default="l128,l512")
    ap.add_argument("--epochs", default="",
                    help="ep01,ep02 (all radii) or 'l128:ep01,ep03;l512:ep01'")
    ap.add_argument("--auto-epochs", action="store_true",
                    help="use the epochs shared by every radius")
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", default="A,B,BD3,BD3z")
    ap.add_argument("--lam-grid", default="1e-4,1e-3")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--maxiter", type=int, default=100, help="arm A L-BFGS iterations")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fixed-init-seed", type=int, default=None,
                    help="use this canonical init for every head (variance decomposition)")
    ap.add_argument("--fixed-pair-seed", type=int, default=None,
                    help="use this pair-shuffle seed for every head (variance decomposition)")
    ap.add_argument("--epochs-readout", type=int, default=40)
    ap.add_argument("--dump-final-epoch", type=int, default=0,
                    help="also dump the final-epoch (not val-best) scores/head under sNN/final/")
    ap.add_argument("--sched-epochs", type=int, default=0,
                    help="cosine LR schedule length in epochs (0 = epochs-readout); "
                         "use with a shorter --epochs-readout to separate LR schedule from early stopping")
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--legacy-check-round1", action="store_true",
                    help="compare legacy-mode test records with round-1 numbers")
    ap.add_argument("--legacy-tol", type=float, default=1e-5)
    args = ap.parse_args(argv)

    t0 = time.time()
    args.radii = [r.strip() for r in args.radii.split(",") if r.strip()]
    args.arms = parse_arm_list(args.arms)
    args.lam_grid = parse_float_list(args.lam_grid)
    args.seeds = parse_int_list(args.seeds)
    if len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("[matrix] ERROR: duplicate --seeds")
    if not args.radii:
        raise SystemExit("[matrix] ERROR: empty --radii")
    if args.legacy_check_round1 and args.legacy_emb_dir is None:
        raise SystemExit("[matrix] ERROR: --legacy-check-round1 requires --legacy-emb-dir")

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    log(f"args: {json.dumps(vars(args), default=str, sort_keys=True)}")

    split_df = pd.read_parquet(args.split_table)
    need_cols = {"beatmap_id", "loss", "player_id", "player_id_base", "split"}
    missing = need_cols - set(split_df.columns)
    if missing:
        raise SystemExit(f"[matrix] ERROR: split table missing columns {sorted(missing)}")
    unknown_splits = set(split_df["split"].unique()) - set(SPLITS)
    if unknown_splits:
        log(f"WARN split table has extra split values {sorted(unknown_splits)} (ignored)")

    units = discover_units(args)
    log(f"units ({len(units)}): {fmt_units(units)}")
    canonical, id_audit = build_canonical_ids(units)
    shared = build_shared_pairs(split_df, canonical, args)
    used = train_used_indices(split_df, canonical)
    used_ids = canonical["train"][used]

    need_views = tuple(sorted({GKEY[a] for a in args.arms if a in MLP_ARMS and GKEY[a]}))
    validate_required_views(units, need_views)
    dim = npz_feature_dim(units[0][2] / "emb_train.npz")
    init_seeds = ([int(args.fixed_init_seed)] if args.fixed_init_seed is not None
                  else list(args.seeds))
    states, init_hash, per_seed_hash = build_canonical_states(
        dim, args.hidden, init_seeds)
    torch.save({"states": states, "seeds": [int(s) for s in args.seeds],
                "init_hash": init_hash,
                "construction": "torch.manual_seed(seed) -> MLP f -> MLP h; "
                                "B shares f, BD3/BD3z share f and h"},
               out / "init_states.pt")
    log(f"canonical init sha256={init_hash[:16]}... dim={dim} hidden={args.hidden}")

    run_config = {
        "schema": "dcr.radius_readout_matrix.v1",
        "status": "running",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(),
        "command": " ".join(shlex.quote(x) for x in [sys.executable] + sys.argv),
        "argv": sys.argv,
        "mode": "legacy" if args.legacy_emb_dir is not None else "matrix",
        "emb_root": None if args.emb_root is None else str(args.emb_root),
        "legacy_emb_dir": None if args.legacy_emb_dir is None else str(args.legacy_emb_dir),
        "radii": list(dict.fromkeys(r for r, _, _ in units)),
        "epochs": {r: [e for rr, e, _ in units if rr == r]
                   for r in dict.fromkeys(r for r, _, _ in units)},
        "units": [{"radius": r, "epoch": e, "path": str(d)} for r, e, d in units],
        "split_table": str(args.split_table),
        "out_dir": str(out),
        "hyperparams": {
            "arms": list(args.arms),
            "lam_grid": [float(x) for x in args.lam_grid],
            "max_pairs": int(args.max_pairs),
            "maxiter": int(args.maxiter),
            "seeds": [int(s) for s in args.seeds],
            "epochs_readout": int(args.epochs_readout),
            "patience": int(args.patience),
            "batch_pairs": int(args.batch_pairs),
            "lr": float(args.lr),
            "wd": float(args.wd),
            "hidden": int(args.hidden),
            "threads": int(args.threads),
            "device": str(args.device),
        },
        "protocol": {
            "features": "z / zmean / zg each L2-normalised then z-scored with the "
                        "unit's train-split statistics",
            "stats_used": "train charts present in both the split table and the embeddings",
            "pairs": "pair_arrays: train cap=max_pairs seed=0, val/test full; sampled once "
                     "on the shared canonical chart set",
            "pair_shuffle": "np.random.default_rng(seed).permutation per readout epoch; "
                            "same stream for every (radius, epoch)",
            "arm_A": "weighted BT + L2, lambda on val record, beta val->test",
            "mlp_recipe": "AdamW lr=1e-3 wd=1e-4, 8192 pairs/step, <=40 epochs, "
                          "val-record early stop patience 6, clip 1.0, cosine LR",
            "ensemble": "chart-wise mean of seed scores; beta fitted on the val ensemble "
                        "and frozen for test",
        },
        "init": {
            "sha256": init_hash,
            "per_seed_sha256": {str(k): v for k, v in per_seed_hash.items()},
            "construction": "one canonical (f, h) per seed under torch.manual_seed(seed); "
                            "B clones f, BD3/BD3z clone the same f and h",
            "file": "init_states.pt",
        },
        "data": {
            "shared_charts": {s: int(canonical[s].size) for s in SPLITS},
            "pairs": {s: int(shared["rows"][s]["n_pairs"]) for s in SPLITS},
            "rows": {s: int(shared["rows"][s]["n_rows"]) for s in SPLITS},
            "id_audit": id_audit,
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
        },
        "results_file": "results.json",
    }
    write_json(out / "run_config.json", run_config)

    results: dict = {}
    units_detail = []
    for radius, epoch, unit_dir in units:
        log(f"===== unit {radius}/{epoch}: {unit_dir}")
        tu = time.time()
        prep = prepare_unit_data(unit_dir, canonical, used, need_views)
        unit_out = out / radius / epoch
        unit_out.mkdir(parents=True, exist_ok=True)
        payload = {}
        for key in ("z", "zg", "zmean"):
            if key not in prep["stats"]:
                continue
            mu, sd = prep["stats"][key]
            suffix = "" if key == "z" else ("_g" if key == "zg" else "_m")
            payload[f"mu{suffix}"] = mu
            payload[f"sd{suffix}"] = sd
        payload["used_ids"] = used_ids
        payload["n_used"] = np.asarray([used_ids.size], dtype=np.int64)
        np.savez(unit_out / "feature_stats.npz", **payload)

        w_a, a_metrics = fit_arm_a(prep, shared["pairs"], args, unit_out, canonical)
        unit_result = {
            "A": {"seeds": [], "seed_ids": [],
                  "ensemble": dict(a_metrics, radius=radius, epoch=epoch)},
        }
        unit_result.update(fit_mlp_arms(prep, shared["pairs"], canonical, w_a, states,
                                        args, unit_out, radius, epoch))
        results.setdefault(radius, {})[epoch] = unit_result
        write_json(out / "results.json", results)
        detail = {
            "radius": radius, "epoch": epoch, "path": str(unit_dir),
            "elapsed_s": round(time.time() - tu, 1),
            "A": {"test_record": unit_result["A"]["ensemble"]["test"]["record"],
                  "lam": unit_result["A"]["ensemble"]["lam"]},
            "arms": {kind: {"test_record": unit_result[kind]["ensemble"]["test"]["record"],
                            "best_eps": [m["best_ep"] for m in unit_result[kind]["seeds"]]}
                     for kind in MLP_ARMS if kind in unit_result},
        }
        units_detail.append(detail)
        log(f"unit {radius}/{epoch} done in {time.time() - tu:.1f}s")

    write_json(out / "results.json", results)
    run_config["status"] = "done"
    run_config["elapsed_s"] = round(time.time() - t0, 1)
    run_config["results_summary"] = units_detail
    write_json(out / "run_config.json", run_config)

    rc = 0
    if args.legacy_check_round1:
        check = legacy_round1_check(results, args)
        write_json(out / "legacy_check.json", check)
        for c in check["checks"]:
            if c.get("skipped"):
                log(f"round1-check SKIP {c['name']}: {c['reason']}")
            else:
                log(f"round1-check {'PASS' if c['pass'] else 'FAIL'} {c['name']}: "
                    f"got={c['got']:.9f} expected={c['expected']:.9f} "
                    f"|delta|={c['abs_delta']:.3e} tol={args.legacy_tol:g}")
        log(f"round1-check overall {'PASS' if check['passed'] else 'FAIL'}")
        if not check["passed"]:
            rc = 1

    log(f"DONE elapsed={time.time() - t0:.1f}s out={out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())