#!/usr/bin/env python
"""S512-L attention-radius readout matrix evaluation (L128 vs L512).

Reads the paired-pretraining readout matrix::

    MATRIX_ROOT/{radius}/{epoch}/{arm}/{ensemble,s00,s01,s02}/scores_{val,test}.parquet

with arm in {A,B,BD3,BD3z} and optionally
ensemble/metrics_ensemble.json.  Every score file has columns
beatmap_id (int64) and x (float64), higher = harder.

The script reports, in eval.json / summary.md:

1. per radius/arm at the selected epoch: val/test record, pair, macro, beta
   (val-fit, frozen on test), clean-val beta and its test record, n pairs;
2. the main B-ensemble comparison, L512 - L128 test record, with a
   player_id_base cluster paired bootstrap (shared resample indices);
   the same delta is also reported per readout seed (seed k vs seed k);
3. readout contrasts BD3-B, BD3z-B, BD3-BD3z per radius and the
   cross-radius interaction (BD3-B)_L512 - (BD3-B)_L128;
4. pre-registered chart-length subgroups (both charts <=500 s and at least
   one in 300-500 s; both charts <=500 s) with actual input lengths;
5. a matched-epoch table (B ensemble delta on every epoch shared by both
   radii) and the val-ensemble-record curve for every radius/epoch/arm;
6. the optional old-checkpoint mask-swap diagnostic
   (--mask-swap-dir with l128_scores.parquet, l512_scores.parquet,
   beta.json).

Pair construction, beta fitting and the point metrics reuse
fit_core_readout.pair_arrays / fit_beta / metrics.  The bootstrap uses
pre-aggregated per-cluster loss sums, so all variants are evaluated on
exactly the same resampled player clusters.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402

ARMS = ("A", "B", "BD3", "BD3z")
REQUIRED_ARMS = ("A", "B", "BD3", "BD3z")
SPLITS = ("val", "test")
VAR_ENSEMBLE = "ensemble"

WARNINGS: list[str] = []


# --------------------------------------------------------------------------
# small utilities


def log(msg: str) -> None:
    print(f"[radius-eval] {msg}", flush=True)


def warn(msg: str) -> None:
    WARNINGS.append(str(msg))
    log(f"WARNING: {msg}")


def fail(msg: str) -> None:
    raise SystemExit(f"ERROR: {msg}")


def resolve_path(p) -> Path:
    """Resolve a possibly repo-relative default path."""
    path = Path(p)
    if path.exists():
        return path
    if not path.is_absolute():
        cand = ROOT / path
        if cand.exists():
            return cand
    return path


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def f6(v) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "nan"
    return f"{x:.6f}"


def ci_str(obj) -> str:
    lo, hi = obj["ci95"]
    return f"[{f6(lo)}, {f6(hi)}]"


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return "\n".join(out)


def epoch_sort_key(tag: str):
    m = re.search(r"(\d+)$", str(tag))
    if m:
        return (0, int(m.group(1)), str(tag))
    return (1, 0, str(tag))


def find_record(obj, split: str):
    """Best-effort extraction of {split: {record: ...}} from a metrics json."""
    if not isinstance(obj, dict):
        return None
    if split in obj and isinstance(obj[split], dict):
        rec = obj[split].get("record")
        if isinstance(rec, (int, float)) and not isinstance(rec, bool) and math.isfinite(float(rec)):
            return float(rec)
    for key in (f"{split}.record", f"{split}_record"):
        if key in obj and isinstance(obj[key], (int, float)) and not isinstance(obj[key], bool):
            return float(obj[key])
    for key, val in obj.items():
        if key in SPLITS or key in ("train", "test_clean_val", "val_clean", "clean_val"):
            continue
        if isinstance(val, dict):
            rec = find_record(val, split)
            if rec is not None:
                return rec
    return None


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not json serializable: {type(o)}")


# --------------------------------------------------------------------------
# score loading


class ScoreCache:
    def __init__(self):
        self._data: dict[Path, pd.Series] = {}

    def get(self, path) -> pd.Series:
        p = Path(path)
        if p not in self._data:
            self._data[p] = load_scores(p)
        return self._data[p]


def load_scores(path) -> pd.Series:
    p = Path(path)
    if not p.exists():
        fail(f"score file not found: {p}")
    df = pd.read_parquet(p)
    if "x" not in df.columns:
        if "score" in df.columns:
            df = df.rename(columns={"score": "x"})
        else:
            fail(f"{p}: expected an 'x' column, got {list(df.columns)}")
    if "beatmap_id" not in df.columns:
        fail(f"{p}: expected a 'beatmap_id' column, got {list(df.columns)}")
    df = df[["beatmap_id", "x"]].copy()
    df["beatmap_id"] = pd.to_numeric(df["beatmap_id"], errors="coerce")
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    n_bad = int(df["beatmap_id"].isna().sum() + df["x"].isna().sum())
    df = df.dropna()
    df["beatmap_id"] = df["beatmap_id"].astype(np.int64)
    n_dup = int(df["beatmap_id"].duplicated().sum())
    if n_dup:
        df = df.drop_duplicates("beatmap_id", keep="first")
    if df.empty:
        fail(f"score file is empty after cleaning: {p}")
    if n_bad or n_dup:
        warn(f"{p}: dropped {n_bad} non-finite rows and {n_dup} duplicate beatmap ids")
    vals = df["x"].to_numpy(np.float64)
    if not np.isfinite(vals).all():
        fail(f"{p}: non-finite scores remain")
    return pd.Series(vals, index=df["beatmap_id"].to_numpy(np.int64), name=str(p))


def read_ids_file(path: Path) -> list[int]:
    if not Path(path).exists():
        fail(f"val-unseen ids file not found: {path}")
    ids = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ids.append(int(s))
        except ValueError:
            fail(f"{path}: cannot parse beatmap id {s!r}")
    if not ids:
        fail(f"{path}: empty val-unseen ids file")
    return ids


# --------------------------------------------------------------------------
# pair tables and clustered loss sums


def cluster_labels(tab: pd.DataFrame, pp: np.ndarray):
    """Map each pair's player group to a player_id_base cluster (0..n_cl-1)."""
    groups = [g for _, g in tab.groupby("player_id", sort=False)]
    base = [int(g["player_id_base"].iloc[0]) for g in groups]
    uniq = {b: i for i, b in enumerate(sorted(set(base)))}
    mapped = np.asarray([uniq[b] for b in base], np.int64)
    return mapped[pp], len(uniq)


def build_pairs(split_df: pd.DataFrame, split: str, common_ids, seed: int, label: str):
    ids = np.asarray(sorted(int(x) for x in common_ids), np.int64)
    index = {int(b): i for i, b in enumerate(ids)}
    mask = (split_df["split"] == split) & split_df["beatmap_id"].astype(np.int64).isin(index)
    tab = split_df[mask].reset_index(drop=True)
    if tab.empty:
        fail(f"{label}: split={split} rows and score charts do not intersect")
    ia, ib, y, w, pp = pair_arrays(tab, index, 0, int(seed))
    if len(y) == 0:
        fail(f"{label}: pair_arrays produced no pairs for split={split}")
    cl, n_cl = cluster_labels(tab, pp)
    return {
        "label": label,
        "split": split,
        "ids": ids,
        "index": index,
        "tab": tab,
        "ia": ia,
        "ib": ib,
        "y": y,
        "w": w,
        "pp": pp,
        "cl": cl,
        "n_cl": int(n_cl),
        "n_clusters_with_pairs": int(len(np.unique(cl))),
        "n_players": int(pp.max()) + 1 if len(pp) else 0,
        "n_pairs": int(len(y)),
        "n_rows": int(len(tab)),
        "n_charts": int(tab["beatmap_id"].astype(np.int64).nunique()),
    }


def loss_values(x: np.ndarray, beta: float, pairs: dict) -> np.ndarray:
    d = x[pairs["ib"]] - x[pairs["ia"]]
    u = float(beta) * d
    return np.logaddexp(0.0, u) - pairs["y"].astype(np.float64) * u


def pair_sums(x: np.ndarray, beta: float, pairs: dict):
    return sums_from_loss(loss_values(x, beta, pairs), pairs["w"], pairs["cl"], pairs["n_cl"])


def sums_from_loss(loss, w, cl, n_cl: int):
    loss = np.asarray(loss, np.float64)
    w = np.asarray(w, np.float64)
    cl = np.asarray(cl, np.int64)
    return {
        "wl": np.bincount(cl, weights=w * loss, minlength=n_cl),
        "sw": np.bincount(cl, weights=w, minlength=n_cl),
        "sl": np.bincount(cl, weights=loss, minlength=n_cl),
        "sn": np.bincount(cl, minlength=n_cl).astype(np.float64),
    }


def record_of(sums: dict) -> float:
    return float(sums["wl"].sum() / max(1e-12, sums["sw"].sum()))


def bootstrap_records(sums_list: list[dict], n_cl: int, reps: int,
                      tag: str, seed: int, chunk: int = 200) -> np.ndarray:
    """Cluster bootstrap records for every variant on the same resample indices.

    Resample counts are drawn in chunks from one deterministic RNG stream (same
    draw order as a full (reps, n_cl) matrix) so the peak memory stays small.
    """
    W = np.stack([np.asarray(s["wl"], np.float64) for s in sums_list])
    S = np.stack([np.asarray(s["sw"], np.float64) for s in sums_list])
    out = np.empty((int(reps), len(sums_list)), np.float64)
    rng = np.random.default_rng([int(seed), int(zlib.crc32(str(tag).encode("utf-8")))])
    for start in range(0, int(reps), int(chunk)):
        b = min(int(chunk), int(reps) - start)
        counts = np.zeros((b, int(n_cl)), np.int32)
        for r in range(b):
            pick = rng.integers(0, int(n_cl), size=int(n_cl))
            counts[r] = np.bincount(pick, minlength=int(n_cl))
        c = counts.astype(np.float64)
        out[start:start + b] = (c @ W.T) / np.maximum(c @ S.T, 1e-12)
    return out


def delta_obj(left_name, left_record, right_name, right_record, reps_vec,
              n_pairs=None, n_clusters=None, reps=None, extra=None) -> dict:
    v = np.asarray(reps_vec, np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        ci = [float("nan"), float("nan")]
        mean = float("nan")
    else:
        ci = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        mean = float(v.mean())
    out = {
        "left": str(left_name),
        "left_record": float(left_record),
        "right": str(right_name),
        "right_record": float(right_record),
        "point": float(right_record - left_record),
        "ci95": ci,
        "bootstrap_mean": mean,
        "reps": int(reps) if reps is not None else int(v.size),
        "n_pairs": int(n_pairs) if n_pairs is not None else None,
        "n_clusters": int(n_clusters) if n_clusters is not None else None,
    }
    if extra:
        out.update(extra)
    return out


def interaction_obj(components: dict, left_name: str, right_name: str,
                    reps_vec, point: float, n_pairs: int, n_clusters: int, reps: int) -> dict:
    v = np.asarray(reps_vec, np.float64)
    v = v[np.isfinite(v)]
    ci = ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
          if v.size else [float("nan")] * 2)
    return {
        "left": left_name,
        "right": right_name,
        "point": float(point),
        "ci95": ci,
        "bootstrap_mean": float(v.mean()) if v.size else float("nan"),
        "reps": int(reps),
        "n_pairs": int(n_pairs),
        "n_clusters": int(n_clusters),
        "components": components,
    }


# --------------------------------------------------------------------------
# epoch discovery / selection


def discover_epochs(radius_dir: Path, arms) -> list[str]:
    if not radius_dir.is_dir():
        return []
    epochs = []
    for d in sorted(radius_dir.iterdir()):
        if not d.is_dir():
            continue
        for arm in arms:
            if (d / arm / "ensemble" / "scores_val.parquet").exists():
                epochs.append(d.name)
                break
    return sorted(epochs, key=epoch_sort_key)


def val_record_for_dir(radius_dir: Path, epoch: str, split_df: pd.DataFrame,
                       sc: ScoreCache, seed: int):
    """Read the stored ensemble val record, else recompute it from scores."""
    arm_dir = radius_dir / epoch / "B" / "ensemble"
    metrics_path = arm_dir / "metrics_ensemble.json"
    obj = read_json(metrics_path) if metrics_path.exists() else None
    rec = find_record(obj, "val") if obj is not None else None
    if rec is not None:
        return float(rec), "metrics_ensemble.json"
    scores_path = arm_dir / "scores_val.parquet"
    if not scores_path.exists():
        return None, "missing"
    series = sc.get(scores_path)
    ids = sorted(int(x) for x in series.index)
    index = {b: i for i, b in enumerate(ids)}
    tab = split_df[(split_df["split"] == "val")
                   & split_df["beatmap_id"].astype(np.int64).isin(index)].reset_index(drop=True)
    if tab.empty:
        fail(f"cannot recompute val record for {scores_path}: no val rows")
    ia, ib, y, w, pp = pair_arrays(tab, index, 0, int(seed))
    if len(y) == 0:
        fail(f"cannot recompute val record for {scores_path}: no pairs")
    x = series.reindex(ids).to_numpy(np.float64)
    beta, _ = fit_beta(x, ia, ib, y, w)
    m = metrics(x, ia, ib, y, w, pp, beta)
    return float(m["record"]), "recomputed"


def select_epochs(args, matrix_root: Path, split_df: pd.DataFrame, sc: ScoreCache):
    radii = [args.radius_128, args.radius_512]
    available = {r: discover_epochs(matrix_root / r, args.arm_list) for r in radii}
    for r in radii:
        if not (matrix_root / r).is_dir():
            fail(f"radius directory not found: {matrix_root / r}\n"
                 "  please pass the actual directory names via --radius-128/--radius-512")
        if not available[r]:
            fail(f"radius {r}: no epoch directories with arm/ensemble/scores_val.parquet under "
                 f"{matrix_root / r}")

    raw = args.epochs_json
    requested = None
    if raw is not None:
        p = Path(raw)
        if p.is_file():
            try:
                requested = json.loads(p.read_text())
            except Exception as exc:
                fail(f"--epochs-json file is not valid JSON: {raw} ({exc!r})")
        else:
            try:
                requested = json.loads(raw)
            except Exception as exc:
                fail(f"--epochs-json is neither valid JSON nor a file path: {raw!r} ({exc!r})")
        if not isinstance(requested, dict):
            fail('--epochs-json must be a mapping radius -> epoch, '
                 'e.g. \'{"l128":"ep03","l512":"ep05"}\'')
        requested = {str(k): str(v) for k, v in requested.items()}

    selected = {}
    sources = {}
    candidates = {}
    for r in radii:
        candidates[r] = []
        if requested is not None and r in requested:
            epoch = requested[r]
            if epoch not in available[r]:
                fail(f"radius {r}: epoch {epoch!r} from --epochs-json not found; "
                     f"available: {available[r]}")
            selected[r] = epoch
            sources[r] = "epochs-json"
            continue
        if not args.downstream_best:
            if requested is not None and r not in requested:
                fail(f"radius {r}: --epochs-json does not specify this radius and "
                     "--downstream-best is not set")
            fail("must pass --epochs-json (radius -> epoch) and/or --downstream-best")
        best = None
        for epoch in available[r]:
            rec, src = val_record_for_dir(matrix_root / r, epoch, split_df, sc, args.seed)
            if rec is None:
                candidates[r].append({"epoch": epoch, "val_record": None, "source": src})
                continue
            candidates[r].append({"epoch": epoch, "val_record": float(rec), "source": src})
            if best is None or rec < best[0]:
                best = (rec, epoch, src)
        if best is None:
            fail(f"radius {r}: --downstream-best found no usable B-ensemble val record")
        selected[r] = best[1]
        sources[r] = f"downstream-best ({best[2]})"
        log(f"[select] {r}: {best[1]} by B ensemble val record {best[0]:.6f} ({best[2]})")
    return selected, sources, available, candidates


# --------------------------------------------------------------------------
# primary analysis


def variant_dirs(seeds):
    return [(VAR_ENSEMBLE, "ensemble")] + [(f"s{sd:02d}", f"s{sd:02d}") for sd in seeds]


def metric_values(x: np.ndarray, pairs: dict, beta: float) -> dict:
    """Exact vectorized replica of fit_core_readout.metrics.

    The reference macro loop takes O(n_pairs * n_player_groups); this version is
    O(n_pairs) via bincount and is used for the extra seed/epoch/clean-val
    diagnostics.  Reported arm-level val/test metrics still go through
    fit_core_readout.metrics.
    """
    d = x[pairs["ib"]] - x[pairs["ia"]]
    z = float(beta) * d
    loss = np.logaddexp(0.0, z) - pairs["y"].astype(np.float64) * z
    # keep the reference record denominator in float32 exactly like metrics()
    w = pairs["w"]
    record = float((w * loss).sum() / w.sum())
    pair = float(loss.mean())
    n_players = int(pairs.get("n_players", 0))
    if n_players > 0:
        sums = np.bincount(pairs["pp"], weights=loss, minlength=n_players)
        cnts = np.bincount(pairs["pp"], minlength=n_players)
        keep = cnts > 0
        macro = float(np.mean(sums[keep] / cnts[keep])) if keep.any() else float("nan")
    else:
        macro = float("nan")
    return {"record": record, "pair": pair, "macro": macro,
            "beta": float(beta), "n": int(len(loss))}


def metrics_block(mv, mt, beta, beta_c, mc, n_val, n_test) -> dict:
    def m(mdict):
        return {k: float(mdict[k]) for k in ("record", "pair", "macro")} | {"n": int(mdict["n"])}

    out = {
        "beta": float(beta),
        "val": m(mv),
        "test": m(mt),
        "n_val_pairs": int(n_val),
        "n_test_pairs": int(n_test),
    }
    if beta_c is not None:
        out["clean_val_beta"] = float(beta_c)
        out["test_clean_val"] = m(mc)
    return out


def run_primary(args, matrix_root: Path, split_df: pd.DataFrame, sc: ScoreCache,
                selected: dict, unseen_ids: list[int]):
    r128, r512 = args.radius_128, args.radius_512
    radii = [r128, r512]
    seeds = args.seed_list
    arms = args.arm_list

    # ---------------------------------------------------------------- load
    raw_scores = {}
    missing = []
    for radius in radii:
        for arm in arms:
            base = matrix_root / radius / selected[radius] / arm
            if (arm == "A"
                    and not (base / "ensemble" / "scores_val.parquet").exists()
                    and (base / "scores_val.parquet").exists()):
                # The matrix stores arm A as a single deterministic linear fit
                # (A/scores_{split}.parquet) with no seed dimension.  Register
                # it under every variant so the seed-level diagnostics read 0
                # for A instead of failing; A is only a reference arm.
                entry = {split: sc.get(base / f"scores_{split}.parquet")
                         for split in SPLITS}
                for variant, _vdir in variant_dirs(seeds):
                    raw_scores[(radius, arm, variant)] = entry
                continue
            for variant, vdir in variant_dirs(seeds):
                entry = {}
                for split in SPLITS:
                    path = base / vdir / f"scores_{split}.parquet"
                    if not path.exists():
                        missing.append(str(path))
                        continue
                    entry[split] = sc.get(path)
                if len(entry) == 2:
                    raw_scores[(radius, arm, variant)] = entry
    if missing:
        fail("missing required score files ({}):\n{}".format(
            len(missing), "\n".join(f"  - {p}" for p in missing)))
    if not raw_scores:
        fail("no score variants could be loaded")

    # common chart sets across every radius/arm/seed variant
    val_sets = [set(v["val"].index.tolist()) for v in raw_scores.values()]
    test_sets = [set(v["test"].index.tolist()) for v in raw_scores.values()]
    val_common = sorted(set.intersection(*val_sets))
    test_common = sorted(set.intersection(*test_sets))
    if not val_common:
        fail("empty common val chart set across variants")
    if not test_common:
        fail("empty common test chart set across variants")
    max_val = max(len(s) for s in val_sets)
    max_test = max(len(s) for s in test_sets)
    if len(val_common) < max_val:
        warn(f"common val chart set has {len(val_common)} charts, max per-file coverage is {max_val}")
    if len(test_common) < max_test:
        warn(f"common test chart set has {len(test_common)} charts, max per-file coverage is {max_test}")

    val_pd = build_pairs(split_df, "val", val_common, args.seed, "primary")
    test_pd = build_pairs(split_df, "test", test_common, args.seed, "primary")

    # clean-val (SSL-unseen) beta calibration pair set: same chart_index as val
    unseen_set = {int(x) for x in unseen_ids}
    clean_keep = unseen_set & set(val_common)
    clean_tab = split_df[(split_df["split"] == "val")
                         & split_df["beatmap_id"].astype(np.int64).isin(clean_keep)].reset_index(drop=True)
    if clean_tab.empty:
        fail("no val rows for --val-unseen-ids within the common val chart set")
    cia, cib, cy, cw, cpp = pair_arrays(clean_tab, val_pd["index"], 0, args.seed + 1)
    if len(cy) == 0:
        fail("clean-val pair set is empty")
    clean_meta = {
        "n_ids_file": int(len(unseen_ids)),
        "n_ids_used": int(len(clean_keep)),
        "n_ids_missing_from_common": int(len(unseen_set - set(val_common))),
        "n_pairs": int(len(cy)),
        "n_charts": int(clean_tab["beatmap_id"].astype(np.int64).nunique()),
    }
    if clean_meta["n_ids_missing_from_common"]:
        warn(f"{clean_meta['n_ids_missing_from_common']} unseen val ids are not in the common val set")
    log(f"[primary] val charts={len(val_common)} pairs={val_pd['n_pairs']} "
        f"test charts={len(test_common)} pairs={test_pd['n_pairs']} "
        f"clean-val charts={clean_meta['n_charts']} pairs={clean_meta['n_pairs']}")

    # -------------------------------------------------- per-variant betas
    variant_metrics = {}
    variant_sums = {}
    variant_order = []
    for radius in radii:
        for arm in arms:
            for variant, _vdir in variant_dirs(seeds):
                key = (radius, arm, variant)
                entry = raw_scores[key]
                x_val = entry["val"].reindex(val_common).to_numpy(np.float64)
                x_test = entry["test"].reindex(test_common).to_numpy(np.float64)
                if not np.isfinite(x_val).all() or not np.isfinite(x_test).all():
                    fail(f"non-finite scores in variant {key}")
                beta, _fit_loss = fit_beta(x_val, val_pd["ia"], val_pd["ib"],
                                           val_pd["y"], val_pd["w"])
                mv = metric_values(x_val, val_pd, beta)
                mt = metric_values(x_test, test_pd, beta)
                if variant == VAR_ENSEMBLE:
                    # canonical metrics API for the reported arm-level numbers
                    mv = metrics(x_val, val_pd["ia"], val_pd["ib"], val_pd["y"],
                                 val_pd["w"], val_pd["pp"], beta)
                    mt = metrics(x_test, test_pd["ia"], test_pd["ib"], test_pd["y"],
                                 test_pd["w"], test_pd["pp"], beta)
                beta_c, _ = fit_beta(x_val, cia, cib, cy, cw)
                mc = metric_values(x_test, test_pd, beta_c)
                variant_metrics[key] = {
                    "beta": float(beta),
                    "beta_clean_val": float(beta_c),
                    "val": mv,
                    "test": mt,
                    "test_clean_val": mc,
                }
                variant_sums[key] = pair_sums(x_test, beta, test_pd)
                variant_metrics[key]["_x_test"] = x_test
                variant_order.append(key)
    for key in variant_order:
        checks = [variant_metrics[key]["val"]["record"], variant_metrics[key]["test"]["record"]]
        if not all(math.isfinite(float(c)) for c in checks):
            fail(f"non-finite metric for variant {key}: {checks}")

    clean_betas = [variant_metrics[k]["beta_clean_val"] for k in variant_order]
    if clean_meta["n_pairs"] < 50:
        warn(f"clean-val has only {clean_meta['n_pairs']} pairs; "
             "the clean-val beta may be unstable")
    if any(b >= 999.0 or b <= 1.001e-4 for b in clean_betas):
        warn("clean-val beta hit the fit_beta search bounds for at least one variant; "
             "treat the clean-val test record as diagnostic only")

    mat = bootstrap_records([variant_sums[k] for k in variant_order],
                            test_pd["n_cl"], args.reps, "primary", args.seed)
    pos = {k: i for i, k in enumerate(variant_order)}

    def records(radius, arm, variant=VAR_ENSEMBLE):
        return float(variant_metrics[(radius, arm, variant)]["test"]["record"])

    def make_delta(key_left, key_right):
        left_rec = float(variant_metrics[key_left]["test"]["record"])
        right_rec = float(variant_metrics[key_right]["test"]["record"])
        vec = mat[:, pos[key_right]] - mat[:, pos[key_left]]
        return delta_obj(f"{key_left[0]}/{key_left[1]}/{key_left[2]}", left_rec,
                         f"{key_right[0]}/{key_right[1]}/{key_right[2]}", right_rec, vec,
                         n_pairs=test_pd["n_pairs"], n_clusters=test_pd["n_cl"],
                         reps=args.reps)

    # main B comparison and per-seed deltas
    main = {
        "direction": f"{r512} - {r128} (negative => L512 lower record NLL)",
        "ensemble": make_delta((r128, "B", VAR_ENSEMBLE), (r512, "B", VAR_ENSEMBLE)),
        "seeds": {},
    }
    for sd in seeds:
        label = f"s{sd:02d}"
        main["seeds"][label] = make_delta((r128, "B", label), (r512, "B", label))

    # readout contrasts within each radius
    readout = {}
    for radius in radii:
        readout[radius] = {
            "BD3_minus_B": make_delta((radius, "B", VAR_ENSEMBLE), (radius, "BD3", VAR_ENSEMBLE)),
            "BD3z_minus_B": make_delta((radius, "B", VAR_ENSEMBLE), (radius, "BD3z", VAR_ENSEMBLE)),
            "BD3_minus_BD3z": make_delta((radius, "BD3z", VAR_ENSEMBLE), (radius, "BD3", VAR_ENSEMBLE)),
        }

    # cross-radius interaction (BD3-B)_L512 - (BD3-B)_L128
    i_b128, i_bd3_128 = pos[(r128, "B", VAR_ENSEMBLE)], pos[(r128, "BD3", VAR_ENSEMBLE)]
    i_b512, i_bd3_512 = pos[(r512, "B", VAR_ENSEMBLE)], pos[(r512, "BD3", VAR_ENSEMBLE)]
    d128 = mat[:, i_bd3_128] - mat[:, i_b128]
    d512 = mat[:, i_bd3_512] - mat[:, i_b512]
    interaction = {
        "BD3_minus_B_interaction": interaction_obj(
            {"radius_128": float(records(r128, "BD3") - records(r128, "B")),
             "radius_512": float(records(r512, "BD3") - records(r512, "B"))},
            left_name=f"({r128})", right_name=f"({r512})",
            reps_vec=d512 - d128,
            point=float((records(r512, "BD3") - records(r512, "B"))
                        - (records(r128, "BD3") - records(r128, "B"))),
            n_pairs=test_pd["n_pairs"], n_clusters=test_pd["n_cl"], reps=args.reps),
    }
    i_bd3z_128, i_bd3z_512 = pos[(r128, "BD3z", VAR_ENSEMBLE)], pos[(r512, "BD3z", VAR_ENSEMBLE)]
    d128z = mat[:, i_bd3z_128] - mat[:, i_b128]
    d512z = mat[:, i_bd3z_512] - mat[:, i_b512]
    interaction["BD3z_minus_B_interaction"] = interaction_obj(
        {"radius_128": float(records(r128, "BD3z") - records(r128, "B")),
         "radius_512": float(records(r512, "BD3z") - records(r512, "B"))},
        left_name=f"({r128})", right_name=f"({r512})",
        reps_vec=d512z - d128z,
        point=float((records(r512, "BD3z") - records(r512, "B"))
                    - (records(r128, "BD3z") - records(r128, "B"))),
        n_pairs=test_pd["n_pairs"], n_clusters=test_pd["n_cl"], reps=args.reps)

    # --------------------------------------------------------- arms output
    arms_out = {}
    for radius in radii:
        arms_out[radius] = {}
        for arm in arms:
            arm_entry = {"epoch": selected[radius], "seeds": {}}
            for variant, _vdir in variant_dirs(seeds):
                key = (radius, arm, variant)
                vm = variant_metrics[key]
                block = metrics_block(vm["val"], vm["test"], vm["beta"], vm["beta_clean_val"],
                                      vm["test_clean_val"], val_pd["n_pairs"], test_pd["n_pairs"])
                block["n_charts_val"] = int(val_pd["n_charts"])
                block["n_charts_test"] = int(test_pd["n_charts"])
                if variant == VAR_ENSEMBLE:
                    metrics_path = (matrix_root / radius / selected[radius] / arm
                                    / "ensemble" / "metrics_ensemble.json")
                    stored = read_json(metrics_path) if metrics_path.exists() else None
                    if stored is not None:
                        stored_val = find_record(stored, "val")
                        stored_test = find_record(stored, "test")
                        block["stored_record"] = {"val": stored_val, "test": stored_test}
                        for split_name, stored_rec, computed in (
                                ("val", stored_val, vm["val"]["record"]),
                                ("test", stored_test, vm["test"]["record"])):
                            if stored_rec is not None and abs(float(stored_rec) - float(computed)) > 1e-6:
                                warn(f"{radius}/{selected[radius]}/{arm}/{split_name}: stored ensemble "
                                     f"record {stored_rec:.9f} != recomputed {computed:.9f}")
                    arm_entry["ensemble"] = block
                else:
                    arm_entry["seeds"][variant] = block
            arms_out[radius][arm] = arm_entry

    primary_out = {
        "common": {
            "val": {k: val_pd[k] for k in ("n_charts", "n_rows", "n_pairs", "n_cl",
                                           "n_clusters_with_pairs")},
            "test": {k: test_pd[k] for k in ("n_charts", "n_rows", "n_pairs", "n_cl",
                                             "n_clusters_with_pairs")},
        },
        "arms": arms_out,
        "clean_val": clean_meta,
        "main_comparison_B": main,
        "readout_comparisons": readout,
        "interaction": interaction,
        "bootstrap": {
            "reps": int(args.reps),
            "seed": int(args.seed),
            "n_clusters": int(test_pd["n_cl"]),
            "n_clusters_with_pairs": int(test_pd["n_clusters_with_pairs"]),
            "shared_indices": True,
        },
    }
    extras = {
        "val_pd": val_pd,
        "test_pd": test_pd,
        "variant_metrics": variant_metrics,
        "records": records,
        "seeds": seeds,
        "radii": radii,
    }
    return primary_out, extras


# --------------------------------------------------------------------------
# chart-length subgroups


def load_manifest(manifest_path: Path):
    if not Path(manifest_path).exists():
        fail(f"manifest not found: {manifest_path}")
    man = pd.read_parquet(manifest_path)
    need = {"beatmap_id", "n_frames", "n_tokens"}
    missing = need - set(man.columns)
    if missing:
        fail(f"manifest {manifest_path} missing columns: {sorted(missing)}")
    per = man.groupby("beatmap_id", sort=False).agg(
        n_frames=("n_frames", "max"),
        n_tokens=("n_tokens", "sum"),
        n_segments=("n_tokens", "size"),
    )
    per.index = per.index.astype(np.int64)
    return per


def run_subgroups(args, manifest_per: pd.DataFrame, extras: dict):
    test_pd = extras["test_pd"]
    id_ia = test_pd["ids"][test_pd["ia"]]
    id_ib = test_pd["ids"][test_pd["ib"]]
    test_ids = sorted(set(int(x) for x in np.unique(np.concatenate([id_ia, id_ib]))))
    missing = [b for b in test_ids if b not in manifest_per.index]
    if missing:
        fail(f"manifest is missing {len(missing)} test charts needed for subgroup analysis; "
             f"first ids: {missing[:10]}")
    frame_hz = float(args.frame_hz)
    token_hz = float(args.token_hz)
    sec = (manifest_per["n_frames"].astype(np.float64) / frame_hz).to_dict()
    tok = (manifest_per["n_tokens"].astype(np.float64)).to_dict()

    la = np.asarray([sec[int(b)] for b in id_ia], np.float64)
    lb = np.asarray([sec[int(b)] for b in id_ib], np.float64)
    both_le500 = (la <= 500.0) & (lb <= 500.0)
    one_300_500 = both_le500 & (np.maximum(la, lb) >= 300.0)
    groups = {
        "both_le500_one_300_500": {
            "definition_zh": "两谱均 ≤500 s，且至少一张在 300–500 s",
            "mask": one_300_500,
        },
        "both_le500": {
            "definition_zh": "两谱均 ≤500 s",
            "mask": both_le500,
        },
    }

    radii = extras["radii"]
    sums_keys = {}
    for radius in radii:
        for arm in ("B", "BD3z"):
            key = (radius, arm, VAR_ENSEMBLE)
            vm = extras["variant_metrics"][key]
            sums_keys[key] = {
                "x": vm["_x_test"],
                "beta": vm["beta"],
                "record": float(vm["test"]["record"]),
            }

    out = {
        "definitions": {
            "length_source": "manifest n_frames / --frame-hz (chart seconds)",
            "input_length_source": "manifest sum(n_tokens) / --token-hz (actual input seconds)",
            "beta": "full-val beta, frozen; no refitting inside subgroups",
            "bootstrap": "cluster bootstrap inside the subgroup (only player_id_base clusters "
                         "with subgroup pairs); same resample indices for B and BD3z",
        },
        "groups": {},
    }
    for name, spec in groups.items():
        mask = np.asarray(spec["mask"], bool)
        n_pairs = int(mask.sum())
        if n_pairs == 0:
            out["groups"][name] = {
                "definition_zh": spec["definition_zh"],
                "n_pairs": 0,
                "n_players": 0,
                "n_charts": 0,
                "warning": "no test pairs in this subgroup",
            }
            continue
        cl_sub = test_pd["cl"][mask]
        _uniq, inv = np.unique(cl_sub, return_inverse=True)
        n_sub = int(len(np.unique(cl_sub)))
        w_sub = test_pd["w"][mask].astype(np.float64)
        sums_list = []
        order = []
        for radius in radii:
            for arm in ("B", "BD3z"):
                key = (radius, arm, VAR_ENSEMBLE)
                loss = loss_values(sums_keys[key]["x"], sums_keys[key]["beta"], test_pd)
                sums_list.append(sums_from_loss(loss[mask], w_sub, inv.astype(np.int64), n_sub))
                order.append(key)
        smat = bootstrap_records(sums_list, n_sub, args.reps, f"subgroup:{name}", args.seed)
        pos = {k: i for i, k in enumerate(order)}

        def sub_record(key):
            return record_of(sums_list[pos[key]])

        def sub_delta(left_key, right_key):
            vec = smat[:, pos[right_key]] - smat[:, pos[left_key]]
            return delta_obj(f"{left_key[0]}/{left_key[1]}", sub_record(left_key),
                             f"{right_key[0]}/{right_key[1]}", sub_record(right_key), vec,
                             n_pairs=n_pairs, n_clusters=n_sub, reps=args.reps)

        charts = np.unique(np.concatenate([id_ia[mask], id_ib[mask]]))
        tokens = np.asarray([tok[int(b)] for b in charts], np.float64)
        input_sec = tokens / token_hz
        chart_sec = np.asarray([sec[int(b)] for b in charts], np.float64)
        b_delta = sub_delta((radii[0], "B", VAR_ENSEMBLE), (radii[1], "B", VAR_ENSEMBLE))
        z_delta = sub_delta((radii[0], "BD3z", VAR_ENSEMBLE),
                            (radii[1], "BD3z", VAR_ENSEMBLE))
        out["groups"][name] = {
            "definition_zh": spec["definition_zh"],
            "n_pairs": n_pairs,
            "n_players": n_sub,
            "n_charts": int(len(charts)),
            "n_tokens": {
                "mean": float(tokens.mean()),
                "median": float(np.median(tokens)),
                "sum": float(tokens.sum()),
            },
            "input_seconds": {
                "mean": float(input_sec.mean()),
                "median": float(np.median(input_sec)),
            },
            "chart_seconds": {
                "mean": float(chart_sec.mean()),
                "median": float(np.median(chart_sec)),
            },
            "records": {
                "B": {radii[0]: float(sub_record((radii[0], "B", VAR_ENSEMBLE))),
                      radii[1]: float(sub_record((radii[1], "B", VAR_ENSEMBLE)))},
                "BD3z": {radii[0]: float(sub_record((radii[0], "BD3z", VAR_ENSEMBLE))),
                         radii[1]: float(sub_record((radii[1], "BD3z", VAR_ENSEMBLE)))},
            },
            "B_main_delta": b_delta,
            "BD3z_delta": z_delta,
        }
    return out


# --------------------------------------------------------------------------
# matched epochs and val curves


def run_matched_epochs(args, matrix_root: Path, split_df: pd.DataFrame, sc: ScoreCache,
                       available: dict):
    r128, r512 = args.radius_128, args.radius_512
    eps128 = [e for e in available[r128]
              if (matrix_root / r128 / e / "B" / "ensemble" / "scores_val.parquet").exists()
              and (matrix_root / r128 / e / "B" / "ensemble" / "scores_test.parquet").exists()]
    eps512 = [e for e in available[r512]
              if (matrix_root / r512 / e / "B" / "ensemble" / "scores_val.parquet").exists()
              and (matrix_root / r512 / e / "B" / "ensemble" / "scores_test.parquet").exists()]
    common = sorted(set(eps128) & set(eps512), key=epoch_sort_key)
    out = {"common_epochs": common, "rows": {}}
    for epoch in common:
        scores = {}
        missing = []
        for radius in (r128, r512):
            base = matrix_root / radius / epoch / "B" / "ensemble"
            for split in SPLITS:
                path = base / f"scores_{split}.parquet"
                if not path.exists():
                    missing.append(str(path))
                else:
                    scores[(radius, split)] = sc.get(path)
        if missing:
            fail("missing matched-epoch score files:\n" + "\n".join(f"  - {p}" for p in missing))
        val_common = sorted(set(scores[(r128, "val")].index) & set(scores[(r512, "val")].index))
        test_common = sorted(set(scores[(r128, "test")].index) & set(scores[(r512, "test")].index))
        if not val_common or not test_common:
            warn(f"matched epoch {epoch}: empty common chart set; skipped")
            continue
        val_pd = build_pairs(split_df, "val", val_common, args.seed, f"matched:{epoch}")
        test_pd = build_pairs(split_df, "test", test_common, args.seed, f"matched:{epoch}")
        betas = {}
        val_metrics = {}
        test_metrics = {}
        sums = []
        for radius in (r128, r512):
            xv = scores[(radius, "val")].reindex(val_common).to_numpy(np.float64)
            xt = scores[(radius, "test")].reindex(test_common).to_numpy(np.float64)
            beta, _ = fit_beta(xv, val_pd["ia"], val_pd["ib"], val_pd["y"], val_pd["w"])
            betas[radius] = float(beta)
            val_metrics[radius] = metric_values(xv, val_pd, beta)
            test_metrics[radius] = metric_values(xt, test_pd, beta)
            sums.append(pair_sums(xt, beta, test_pd))
        mat = bootstrap_records(sums, test_pd["n_cl"], args.reps,
                                f"matched:{epoch}", args.seed)
        delta = delta_obj(f"{r128} B", float(test_metrics[r128]["record"]),
                          f"{r512} B", float(test_metrics[r512]["record"]),
                          mat[:, 1] - mat[:, 0], n_pairs=test_pd["n_pairs"],
                          n_clusters=test_pd["n_cl"], reps=args.reps)
        out["rows"][epoch] = {
            "n_charts_val": int(val_pd["n_charts"]),
            "n_charts_test": int(test_pd["n_charts"]),
            "n_pairs_val": int(val_pd["n_pairs"]),
            "n_pairs_test": int(test_pd["n_pairs"]),
            "n_clusters": int(test_pd["n_cl"]),
            "l128": {"val_record": float(val_metrics[r128]["record"]),
                     "test_record": float(test_metrics[r128]["record"]),
                     "beta": betas[r128]},
            "l512": {"val_record": float(val_metrics[r512]["record"]),
                     "test_record": float(test_metrics[r512]["record"]),
                     "beta": betas[r512]},
            "B_delta": delta,
        }
    return out


def run_val_curves(args, matrix_root: Path, split_df: pd.DataFrame, sc: ScoreCache,
                   available: dict, selected: dict):
    out = {}
    for radius in (args.radius_128, args.radius_512):
        out[radius] = {"epochs": {}, "selected_epoch": selected[radius]}
        for epoch in available[radius]:
            base = matrix_root / radius / epoch
            arm_paths = {}
            for arm in args.arm_list:
                p = base / arm / "ensemble" / "scores_val.parquet"
                if p.exists():
                    arm_paths[arm] = p
            if not arm_paths:
                continue
            missing_arms = [a for a in args.arm_list if a not in arm_paths]
            scores = {arm: sc.get(p) for arm, p in arm_paths.items()}
            common = sorted(set.intersection(*[set(s.index.tolist()) for s in scores.values()]))
            if not common:
                warn(f"val curve {radius}/{epoch}: empty common chart set; skipped")
                continue
            val_pd = build_pairs(split_df, "val", common, args.seed, f"curve:{radius}:{epoch}")
            arms = {}
            for arm, series in scores.items():
                x = series.reindex(common).to_numpy(np.float64)
                beta, _ = fit_beta(x, val_pd["ia"], val_pd["ib"], val_pd["y"], val_pd["w"])
                m = metric_values(x, val_pd, beta)
                arms[arm] = {"val_record": float(m["record"]), "val_pair": float(m["pair"]),
                             "val_macro": float(m["macro"]), "beta": float(beta)}
            out[radius]["epochs"][epoch] = {
                "n_charts": int(val_pd["n_charts"]),
                "n_pairs": int(val_pd["n_pairs"]),
                "arms": arms,
                "missing_arms": missing_arms,
            }
    return out


# --------------------------------------------------------------------------
# mask-swap diagnostic


def _flatten_scalars(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            out.extend(_flatten_scalars(val, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append((prefix, float(obj)))
    return out


def pick_radius_beta(flat, needle: str):
    cands = [(p, v) for p, v in flat if needle in p.lower()]
    if not cands:
        return None, None
    # prefer the calibration beta over clean-val/auxiliary betas when both exist
    non_clean = [(p, v) for p, v in cands if "clean" not in p.lower()]
    if non_clean:
        cands = non_clean
    beta_cands = [(p, v) for p, v in cands if "beta" in p.lower()]
    if beta_cands:
        cands = beta_cands
    vals = sorted({round(v, 12) for _p, v in cands})
    if len(vals) > 1:
        fail(f"beta.json has conflicting values for radius '{needle}': {cands}")
    return cands[0][1], cands[0][0]


def resolve_swap_betas(obj):
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return float(obj), float(obj), ("beta.json scalar", "beta.json scalar")
    flat = _flatten_scalars(obj)
    if not flat:
        fail("beta.json does not contain any numeric beta value")
    b128, p128 = pick_radius_beta(flat, "128")
    b512, p512 = pick_radius_beta(flat, "512")
    shared = None
    shared_path = None
    for p, v in flat:
        if p.lower() in ("beta", "beta_val", "val_beta", "value"):
            shared, shared_path = v, p
            break
    if b128 is None:
        b128, p128 = shared, (shared_path or "shared")
    if b512 is None:
        b512, p512 = shared, (shared_path or "shared")
    if b128 is None or b512 is None:
        keys = [p for p, _v in flat]
        fail(f"cannot identify per-radius betas in beta.json; flattened keys: {keys}")
    return float(b128), float(b512), (str(p128), str(p512))


def run_mask_swap(args, split_df: pd.DataFrame, sc: ScoreCache):
    if not args.mask_swap_dir:
        return {"skipped": True, "reason": "no --mask-swap-dir"}
    d = Path(args.mask_swap_dir)
    files = {"l128": d / "l128_scores.parquet",
             "l512": d / "l512_scores.parquet",
             "beta": d / "beta.json"}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        fail("mask-swap directory is incomplete:\n" + "\n".join(f"  - {p}" for p in missing))
    s = {name: sc.get(files[name]) for name in ("l128", "l512")}
    obj = read_json(files["beta"])
    if obj is None:
        fail(f"cannot parse beta.json: {files['beta']}")
    b128, b512, beta_src = resolve_swap_betas(obj)
    betas = {"l128": b128, "l512": b512}
    out = {"beta": {"l128": {"value": b128, "source": f"beta.json:{beta_src[0]}"},
                    "l512": {"value": b512, "source": f"beta.json:{beta_src[1]}"}},
           "splits": {}}
    for split in SPLITS:
        tab = split_df[split_df["split"] == split]
        split_ids = set(tab["beatmap_id"].astype(np.int64).tolist())
        common = sorted((set(s["l128"].index) & set(s["l512"].index)) & split_ids)
        if not common:
            fail(f"mask-swap: no common {split} charts between scores and split table")
        pd_ = build_pairs(split_df, split, common, args.seed, f"mask-swap:{split}")
        sums = []
        recs = {}
        for name in ("l128", "l512"):
            x = s[name].reindex(pd_["ids"]).to_numpy(np.float64)
            beta = betas[name]
            recs[name] = metric_values(x, pd_, beta)
            sums.append(pair_sums(x, beta, pd_))
        mat = bootstrap_records(sums, pd_["n_cl"], args.reps,
                                f"mask-swap:{split}", args.seed)
        delta = delta_obj("l128 mask", float(recs["l128"]["record"]),
                          "l512 mask", float(recs["l512"]["record"]),
                          mat[:, 1] - mat[:, 0], n_pairs=pd_["n_pairs"],
                          n_clusters=pd_["n_cl"], reps=args.reps)
        out["splits"][split] = {
            "n_charts": int(pd_["n_charts"]),
            "n_pairs": int(pd_["n_pairs"]),
            "n_clusters": int(pd_["n_cl"]),
            "l128": {k: float(recs["l128"][k]) for k in ("record", "pair", "macro")},
            "l512": {k: float(recs["l512"][k]) for k in ("record", "pair", "macro")},
            "delta": delta,
            "beta": {"l128": betas["l128"], "l512": betas["l512"]},
        }
    return out


# --------------------------------------------------------------------------
# summary.md


def write_summary(path: Path, ev: dict) -> None:
    p = ev["primary"]
    r128 = ev["protocol"]["radius_128"]
    r512 = ev["protocol"]["radius_512"]
    sel = ev["protocol"]["selected_epochs"]
    L = []
    L.append(f"# S512-L 注意力半径读出矩阵评测（{r128} vs {r512}）")
    L.append("")
    L.append(f"- 生成时间：{ev['generated_at']}")
    L.append(f"- 矩阵目录：{ev['inputs']['matrix_root']}")
    L.append(f"- 选取 epoch：{r128} = {sel[r128]['epoch']}（{sel[r128]['source']}），"
             f"{r512} = {sel[r512]['epoch']}（{sel[r512]['source']}）")
    L.append(f"- 主比较方向：Δ = {r512} − {r128}（负值表示 {r512} 的 record NLL 更低、更好）")
    L.append(f"- 统计：player_id_base 聚类配对 bootstrap，{ev['protocol']['reps']} 次，"
             f"seed={ev['protocol']['seed']}；主比较、单 seed 对比、读数对比与跨半径交互"
             "共用同一组重采样索引。")
    L.append("- β 一律在 val 上拟合后冻结到 test；clean-val β 只用 --val-unseen-ids 指定的"
             "未见谱 val pairs 拟合；子组沿用全体 val β，不重新拟合。")
    L.append("- 主表 val/test 的 record/pair/macro 由 fit_core_readout.metrics 计算；"
             "seed 级、matched-epoch 与 clean-val 诊断用同一 loss 公式的向量化聚合。")
    cv = p["common"]["test"]
    L.append(f"- 主共同谱集：val {p['common']['val']['n_charts']} 张 / "
             f"{p['common']['val']['n_pairs']} pairs / {p['common']['val']['n_cl']} 个玩家簇；"
             f"test {cv['n_charts']} 张 / {cv['n_pairs']} pairs / {cv['n_cl']} 个玩家簇。")
    cvd = p["clean_val"]
    L.append(f"- clean-val：ids 文件 {cvd['n_ids_file']} 张，实际用于拟合 {cvd['n_ids_used']} 张 / "
             f"{cvd['n_pairs']} pairs。")
    L.append("")

    # 1 main comparison
    L.append(f"## 1. 主比较：B 集成 test record（{r512} − {r128}）")
    L.append("")
    rows = []
    for radius in (r128, r512):
        e = p["arms"][radius]["B"]["ensemble"]
        rows.append([radius, e["val"]["record"], e["test"]["record"],
                     cv["n_pairs"], p["common"]["test"]["n_cl"]])
    L.append(md_table(["半径", "B 集成 val record", "B 集成 test record", "test pairs", "玩家簇"],
                      [[r[0], f6(r[1]), f6(r[2]), r[3], r[4]] for r in rows]))
    L.append("")
    main = p["main_comparison_B"]["ensemble"]
    L.append(md_table(["比较", "左臂 record", "右臂 record", "Δ 点估计", "95% CI", "bootstrap 均值"],
                      [[f"{r512} − {r128}", f6(main["left_record"]), f6(main["right_record"]),
                        f6(main["point"]), ci_str(main), f6(main["bootstrap_mean"])]]))
    L.append("")
    L.append("### 单 seed 逐 seed 配对 Δ（seed k 对 seed k，各自 val β 冻结）")
    L.append("")
    rows = []
    for label, d in p["main_comparison_B"]["seeds"].items():
        rows.append([label, f6(d["left_record"]), f6(d["right_record"]),
                     f6(d["point"]), ci_str(d), f6(d["bootstrap_mean"])])
    L.append(md_table(["seed", f"{r128} test record", f"{r512} test record",
                       "Δ 点估计", "95% CI", "bootstrap 均值"], rows))
    L.append("")

    # 2 arm metrics
    L.append("## 2. 选中 epoch 的每 radius/arm 指标")
    L.append("")
    for radius in (r128, r512):
        L.append(f"### {radius}（epoch {sel[radius]['epoch']}）")
        L.append("")
        rows = []
        for arm in ev["protocol"]["arms"]:
            e = p["arms"][radius][arm]["ensemble"]
            rows.append([arm, f6(e["val"]["record"]), f6(e["val"]["pair"]), f6(e["val"]["macro"]),
                         f6(e["beta"]), f6(e["test"]["record"]), f6(e["test"]["pair"]),
                         f6(e["test"]["macro"]), f6(e["clean_val_beta"]),
                         f6(e["test_clean_val"]["record"]),
                         e["n_val_pairs"], e["n_test_pairs"]])
        L.append(md_table(["臂", "val record", "val pair", "val macro", "β（val 拟合→test）",
                           "test record", "test pair", "test macro", "clean-val β",
                           "clean-val β 下 test record", "n val pairs", "n test pairs"], rows))
        L.append("")

    # 3 readout comparisons
    L.append("## 3. 读数对比（同 player 聚类重采样）")
    L.append("")
    rows = []
    for radius in (r128, r512):
        for name, label in (("BD3_minus_B", "BD3 − B"), ("BD3z_minus_B", "BD3z − B"),
                            ("BD3_minus_BD3z", "BD3 − BD3z")):
            d = p["readout_comparisons"][radius][name]
            rows.append([radius, label, f6(d["left_record"]), f6(d["right_record"]),
                         f6(d["point"]), ci_str(d)])
    L.append(md_table(["半径", "比较", "左臂 record", "右臂 record", "Δ 点估计", "95% CI"], rows))
    L.append("")
    rows = []
    for name, label in (("BD3_minus_B_interaction",
                         f"(BD3−B)_{r512} − (BD3−B)_{r128}"),
                        ("BD3z_minus_B_interaction",
                         f"(BD3z−B)_{r512} − (BD3z−B)_{r128}")):
        d = p["interaction"][name]
        c = d["components"]
        comp = f"{c['radius_128']:.6f} / {c['radius_512']:.6f}"
        rows.append([label, comp, f6(d["point"]), ci_str(d)])
    L.append(md_table(["跨半径交互", f"分量：{r128} / {r512}", "ΔΔ 点估计", "95% CI"], rows))
    L.append("")

    # 4 subgroups
    L.append("## 4. 预注册谱长子组（test；沿用全体 val β，不重拟合）")
    L.append("")
    rows = []
    for name, label in (("both_le500_one_300_500", "① 两谱 ≤500 s 且至少一张 300–500 s"),
                        ("both_le500", "② 两谱 ≤500 s")):
        g = ev["subgroups"]["groups"].get(name, {})
        if not g or g.get("n_pairs", 0) == 0:
            rows.append([label, 0, 0, 0, "—", "—", "—", "—", "—"])
            continue
        rows.append([
            label, g["n_pairs"], g["n_players"], g["n_charts"],
            f"{f6(g['n_tokens']['mean'])} / {f6(g['n_tokens']['median'])}",
            f"{f6(g['input_seconds']['mean'])} / {f6(g['input_seconds']['median'])}",
            f"{f6(g['B_main_delta']['point'])} {ci_str(g['B_main_delta'])}",
            f"{f6(g['BD3z_delta']['point'])} {ci_str(g['BD3z_delta'])}",
            f"{f6(g['chart_seconds']['mean'])} / {f6(g['chart_seconds']['median'])}",
        ])
    L.append(md_table(["子组", "比较数", "玩家数", "谱数", "tokens 均值/中位",
                       "实际输入秒均值/中位", "B 主 Δ [95% CI]", "BD3z Δ [95% CI]",
                       "谱长秒均值/中位"], rows))
    L.append("")
    L.append("谱长来自 manifest 的 n_frames / frame_hz；实际输入段长来自每谱 sum(n_tokens) / token_hz。")
    L.append("")

    # 5 matched epochs
    L.append("## 5. matched-epoch：两半径共有 epoch 上的 B 集成 Δ")
    L.append("")
    me = ev["matched_epochs"]
    rows = []
    for epoch in me["common_epochs"]:
        row = me["rows"].get(epoch)
        if not row:
            continue
        d = row["B_delta"]
        rows.append([epoch, f6(row["l128"]["test_record"]), f6(row["l512"]["test_record"]),
                     f6(d["point"]), ci_str(d), row["n_pairs_test"], row["n_clusters"]])
    if rows:
        L.append(md_table(["epoch", f"{r128} B test record", f"{r512} B test record",
                           "Δ 点估计", "95% CI", "test pairs", "玩家簇"], rows))
    else:
        L.append("（没有两半径共有的 B 集成 epoch。）")
    L.append("")

    # 6 val curves
    L.append("## 6. 各半径各 epoch 的 val ensemble record 曲线")
    L.append("")
    for radius in (r128, r512):
        L.append(f"### {radius}")
        L.append("")
        epochs = ev["val_curves"][radius]["epochs"]
        rows = []
        for epoch in sorted(epochs, key=epoch_sort_key):
            e = epochs[epoch]
            row = [epoch, e["n_charts"], e["n_pairs"]]
            for arm in ev["protocol"]["arms"]:
                a = e["arms"].get(arm)
                row.append(f6(a["val_record"]) if a else "—")
            row.append(", ".join(e["missing_arms"]) if e.get("missing_arms") else "")
            rows.append(row)
        L.append(md_table(["epoch", "谱数", "val pairs"] + list(ev["protocol"]["arms"]) + ["缺失臂"], rows))
        L.append("")

    # 7 mask swap
    L.append("## 7. 旧 checkpoint 直接换 mask 诊断（可选）")
    L.append("")
    ms = ev.get("mask_swap") or {}
    if ms.get("skipped"):
        L.append("未提供 --mask-swap-dir，跳过。")
    else:
        L.append(f"- β 来源：l128 = {ms['beta']['l128']['source']}（{f6(ms['beta']['l128']['value'])}），"
                 f"l512 = {ms['beta']['l512']['source']}（{f6(ms['beta']['l512']['value'])}）。")
        L.append("")
        rows = []
        for split in SPLITS:
            s = ms["splits"][split]
            d = s["delta"]
            rows.append([split, f6(s["l128"]["record"]), f6(s["l512"]["record"]),
                         f6(d["point"]), ci_str(d), s["n_pairs"], s["n_clusters"]])
        L.append(md_table(["split", "l128 record", "l512 record", "Δ 点估计", "95% CI",
                           "pairs", "玩家簇"], rows))
    L.append("")

    # warnings
    L.append("## 8. 警告与备注")
    L.append("")
    if ev.get("warnings"):
        for w in ev["warnings"]:
            L.append(f"- {w}")
    else:
        L.append("- 无。")
    L.append("")
    L.append("---")
    L.append("")
    L.append("复现命令：")
    L.append("")
    L.append("```bash")
    L.append(ev.get("command", "python scripts/eval_radius_depth.py ..."))
    L.append("```")
    L.append("")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# argparse / main


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix-root", required=True,
                    help="DIR with {radius}/{epoch}/{arm}/{ensemble,s00,...}/scores_{val,test}.parquet")
    ap.add_argument("--split-table",
                    default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--manifest", default="data/processed/full_chart_segments.parquet",
                    help="full_chart_segments.parquet (chart length from n_frames/n_tokens)")
    ap.add_argument("--val-unseen-ids", default="data/processed/full_chart_val_unseen_ids.txt",
                    help="clean-val (SSL-unseen) val chart ids, one per line")
    ap.add_argument("--epochs-json", default=None,
                    help='per-radius epoch mapping, e.g. {"l128":"ep03","l512":"ep05"}; '
                         "may also be a path to a json file")
    ap.add_argument("--downstream-best", action="store_true",
                    help="choose each radius epoch by its B-ensemble val record when not in --epochs-json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-swap-dir", default=None,
                    help="optional dir with l128_scores.parquet, l512_scores.parquet, beta.json")
    ap.add_argument("--arms", default="A,B,BD3,BD3z")
    ap.add_argument("--seeds", default="0,1,2", help="readout seeds (s00/s01/s02)")
    ap.add_argument("--radius-128", dest="radius_128", default="l128")
    ap.add_argument("--radius-512", dest="radius_512", default="l512")
    ap.add_argument("--frame-hz", type=float, default=100.0,
                    help="manifest frame rate (100 Hz -> chart seconds = n_frames/frame_hz)")
    ap.add_argument("--token-hz", type=float, default=50.0,
                    help="token rate (50 Hz -> input seconds = n_tokens/token_hz)")
    args = ap.parse_args(argv)

    args.arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    missing_arms = [a for a in REQUIRED_ARMS if a not in args.arm_list]
    if missing_arms:
        fail(f"--arms must include all required arms {list(REQUIRED_ARMS)}; missing: {missing_arms}")
    args.seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not args.seed_list:
        fail("--seeds must list at least one readout seed")
    if args.reps <= 0:
        fail("--reps must be positive")
    if args.radius_128 == args.radius_512:
        fail("--radius-128 and --radius-512 must differ")
    return args


def main(argv=None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    WARNINGS.clear()
    matrix_root = resolve_path(args.matrix_root)
    split_path = resolve_path(args.split_table)
    manifest_path = resolve_path(args.manifest)
    unseen_path = resolve_path(args.val_unseen_ids)
    if args.mask_swap_dir:
        args.mask_swap_dir = str(resolve_path(args.mask_swap_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not matrix_root.is_dir():
        fail(f"--matrix-root is not a directory: {matrix_root}")
    if not split_path.exists():
        fail(f"split table not found: {split_path}")
    split_df = pd.read_parquet(split_path)
    need_cols = {"player_id", "beatmap_id", "loss", "split", "player_id_base"}
    missing_cols = need_cols - set(split_df.columns)
    if missing_cols:
        fail(f"split table {split_path} missing columns: {sorted(missing_cols)}")
    split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)
    log(f"[input] split table {split_path}: {len(split_df)} rows")

    manifest_per = load_manifest(manifest_path)
    unseen_ids = read_ids_file(unseen_path)
    log(f"[input] manifest charts={len(manifest_per)}; val-unseen ids={len(unseen_ids)}")

    sc = ScoreCache()
    selected, sources, available, candidates = select_epochs(args, matrix_root, split_df, sc)
    log(f"[epoch] selected: {selected}")

    primary, extras = run_primary(args, matrix_root, split_df, sc, selected, unseen_ids)
    log("[primary] main B delta (L512-L128) = "
        f"{primary['main_comparison_B']['ensemble']['point']:.6f} "
        f"CI {primary['main_comparison_B']['ensemble']['ci95']}")

    subgroups = run_subgroups(args, manifest_per, extras)
    log("[subgroups] " + ", ".join(f"{k}: {v.get('n_pairs', 0)} pairs"
                                   for k, v in subgroups["groups"].items()))
    matched = run_matched_epochs(args, matrix_root, split_df, sc, available)
    log(f"[matched] common epochs: {matched['common_epochs']}")
    curves = run_val_curves(args, matrix_root, split_df, sc, available, selected)
    mask_swap_out = run_mask_swap(args, split_df, sc)

    ev = {
        "schema": "dcr.eval_radius_depth.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": "python scripts/eval_radius_depth.py " + " ".join(sys.argv[1:]),
        "inputs": {
            "matrix_root": str(matrix_root),
            "split_table": str(split_path),
            "manifest": str(manifest_path),
            "val_unseen_ids": str(unseen_path),
            "mask_swap_dir": str(args.mask_swap_dir) if args.mask_swap_dir else None,
        },
        "protocol": {
            "radius_128": args.radius_128,
            "radius_512": args.radius_512,
            "arms": list(args.arm_list),
            "seeds": list(args.seed_list),
            "selected_epochs": {r: {"epoch": selected[r], "source": sources[r]}
                                for r in (args.radius_128, args.radius_512)},
            "available_epochs": available,
            "epoch_candidates": candidates,
            "reps": int(args.reps),
            "seed": int(args.seed),
            "frame_hz": float(args.frame_hz),
            "token_hz": float(args.token_hz),
            "delta_direction": f"{args.radius_512} - {args.radius_128} (negative => L512 better)",
            "beta_protocol": "fit on val pairs, freeze on test; clean-val beta uses "
                             "val pairs restricted to --val-unseen-ids; subgroup analyses "
                             "reuse the full-val beta (no refit)",
            "metrics_impl": "arm-level val/test record/pair/macro from "
                            "fit_core_readout.metrics; seed/epoch/clean-val diagnostics use "
                            "an exact vectorized aggregation of the same loss formula",
            "bootstrap": "player_id_base cluster paired bootstrap; shared resample indices "
                         "across radii/arms; percentile 95% CI",
        },
        "primary": primary,
        "subgroups": subgroups,
        "matched_epochs": matched,
        "val_curves": curves,
        "mask_swap": mask_swap_out,
        "warnings": list(WARNINGS),
    }

    eval_path = out_dir / "eval.json"
    summary_path = out_dir / "summary.md"
    eval_path.write_text(json.dumps(ev, indent=1, ensure_ascii=False, default=_json_default) + "\n",
                         encoding="utf-8")
    write_summary(summary_path, ev)
    log(f"[done] wrote {eval_path} and {summary_path} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
