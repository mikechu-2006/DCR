"""Prepare and package Reform calibration and per-chart scores for Full P4 s1."""
import argparse
import json
import shutil
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .build import ROOT, DATA, REFORM, digest, manifest_for, score_table, write_json
from .h4c_heads import CM_FEATURES, D_FEATURES, HEADS, CHECKPOINT, CHECKPOINT_SHA, EXT5_CHECKPOINT_SHA, PUBLISHED, export_heads
from .h4c_inference import CM_CONTRACT, D_CONTRACT, apply_head, external_features, score_d

ANCHOR_INPUTS = REFORM / "feature_id_map.json"
CM_BASE = DATA / "chart_content_cm3p_local.parquet"
CM_ANCHORS = REFORM / "chart_content_cm3p_legacy_cpu.parquet"
CM_ENCODER = ROOT / ".cache/cm3p_model_26cc694/model.safetensors"
SIGNALS = DATA / "rank_signals_1k.parquet"
META = DATA / "beatmap_meta_full.csv"
WHITELIST = ROOT / "manifests/whitelist_1k.csv"
D_ID = "D_ext5"
D_MLP = "D-rank-head.pt"
CM_ID = "cm3p_ext"


def encoder_identities(checkpoint_sha):
    return {"DCR": {"contract": D_CONTRACT, "checkpoint_sha256": checkpoint_sha},
            "CM3P_ext": {"contract": CM_CONTRACT, "checkpoint_sha256": digest(CM_ENCODER)}}


def table_merge(table, checksums, columns):
    return table[columns].join(checksums, how="inner").dropna().reset_index()


def prepare_assets(out, checkpoint, device, batch_size, full):
    out.mkdir(parents=True, exist_ok=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Full P4 s1 D checkpoint missing: {checkpoint}")
    checkpoint_sha = digest(checkpoint)
    export_heads(out, checkpoint)
    heads = {name: json.loads((out / f"{name}.json").read_text()) for name in (D_ID, CM_ID)}
    anchors = pd.read_json(ANCHOR_INPUTS).rename(columns={"feature_beatmap_id": "beatmap_id"})
    anchors = anchors.set_index("beatmap_id", verify_integrity=True)
    anchor_signals = pd.read_parquet(REFORM / "signals.parquet").set_index("bid", verify_integrity=True)
    cm_anchors = pd.read_parquet(CM_ANCHORS).set_index("beatmap_id", verify_integrity=True).loc[anchors.index]
    if not cm_anchors.checksum_ok.all():
        raise ValueError("CM3P anchor checksum failed")
    meta = pd.read_csv(META, usecols=["beatmap_id", "hit_length"]).set_index("beatmap_id")["hit_length"]
    checksums = pd.read_csv(WHITELIST, dtype={"checksum": str}).set_index("beatmap_id")["checksum"].str.lower()
    signals = pd.read_parquet(SIGNALS).set_index("beatmap_id", verify_integrity=True)
    paths = {}
    for row in anchors.itertuples():
        path = ROOT / row.osu_path
        if digest(path, "md5") != row.checksum:
            raise ValueError(f"Reform anchor checksum failed: {path}")
        paths[row.Index] = path

    published = pd.read_parquet(PUBLISHED).set_index("beatmap_id", verify_integrity=True)
    base = published[[D_ID, CM_ID]].copy()
    cm_base = pd.read_parquet(CM_BASE).set_index("beatmap_id", verify_integrity=True)
    cm_missing = cm_base.index[cm_base.checksum_ok & ~cm_base.index.isin(base[CM_ID].dropna().index)]
    cm_inputs = signals[CM_FEATURES].reindex(cm_missing).dropna()
    if len(cm_inputs):
        embeddings = np.stack(cm_base.loc[cm_inputs.index, "embedding"])
        base = base.reindex(base.index.union(cm_inputs.index))
        base.loc[cm_inputs.index, CM_ID] = apply_head(
            heads[CM_ID], np.column_stack([embeddings, cm_inputs.to_numpy()]))
    if full:
        candidates = [*checksums.index.difference(base.index),
                      *base.index[base[D_ID].isna() & ~base.index.isin(anchors.index)]]
        for bid in candidates:
            if bid not in checksums.index or bid not in meta.index:
                continue
            path = ROOT / f"data/osu_cache/{bid}.osu"
            if path.is_file() and digest(path, "md5") == checksums.at[bid]:
                paths[bid] = path
    raw_d = score_d(checkpoint, paths, device, batch_size, head_output=out / D_MLP)
    raw = pd.read_csv(REFORM / "raw_scores.csv").set_index("feature_beatmap_id", verify_integrity=True)
    for bid, path in paths.items():
        if bid in anchors.index:
            extras = anchor_signals.loc[bid, CM_FEATURES].tolist()
            embedding = cm_anchors.at[bid, "embedding"]
            raw.loc[bid, "CM3P_ext"] = apply_head(heads[CM_ID], [*embedding, *extras])
        else:
            continue
        known_length = meta.get(bid) if anchors.at[bid, "checksum"] == checksums.get(bid) else None
        if known_length is not None and (not np.isfinite(known_length) or known_length <= 0):
            known_length = None
        features = external_features(path.read_text(encoding="utf-8-sig"), *extras, known_length)
        raw.loc[bid, "DCR"] = apply_head(heads[D_ID], [raw_d[bid], *np.asarray(features, dtype=np.float32)],
                                        float32=True)
    if full:
        add_ids = sorted(paths.keys() - set(anchors.index))
        added_signals = signals.reindex(add_ids)
        ext = np.column_stack([added_signals[CM_FEATURES], np.log1p(added_signals.n_notes),
                               added_signals.od, np.log(meta.reindex(add_ids))]).astype(np.float32)
        d_features = np.column_stack([[raw_d[bid] for bid in add_ids], ext])
        # Also retain checksum-verified scored rows outside the H4c universe.
        base = base.reindex(base.index.union(add_ids))
        base.loc[add_ids, D_ID] = apply_head(heads[D_ID], d_features, float32=True)

    raw_path = out / "raw_scores.csv"
    raw.reset_index().to_csv(raw_path, index=False)
    inputs = {
        "anchor_feature_map": digest(ANCHOR_INPUTS),
        "signals": digest(REFORM / "signals.parquet"),
        "published_scores": digest(PUBLISHED),
        "cm3p_anchor_content": digest(CM_ANCHORS),
        "cm3p_base_content": digest(CM_BASE),
        "D_base_features": digest(SIGNALS),
        "beatmap_meta": digest(META),
        "D_ext5_head": digest(out / f"{D_ID}.json"),
        "cm3p_ext_head": digest(out / f"{CM_ID}.json"),
        "D_checkpoint": checkpoint_sha,
    }
    write_json(raw_path.with_suffix(".csv.meta.json"), {
        "model_ids": {"DCR": D_ID, "CM3P_ext": CM_ID},
        "inputs_sha256": inputs,
    })
    subprocess.run([sys.executable, str(ROOT / "scripts/fit_reform_isotonic.py"),
                    "--raw-scores", str(raw_path), "--out", str(out / "calibration.json")], check=True, cwd=ROOT)
    methods = {"DCR": D_ID, "CM3P_ext": CM_ID}
    official = anchors[~anchors.is_manual_split]
    for method, col in methods.items():
        ordinary = table_merge(base, checksums, [col])
        course = official[["checksum"]].join(raw[[method]]).rename(columns={method: col}).reset_index()
        table = pd.concat([course, ordinary], ignore_index=True).drop_duplicates(["beatmap_id", "checksum"])
        table.dropna().rename(columns={col: "score"}).to_parquet(out / f"{col}.parquet", index=False)
    write_json(out / "score_tables.json", {
        "calibration": digest(out / "calibration.json"),
        D_MLP: digest(out / D_MLP),
        **{model: digest(out / f"{model}.parquet") for model in methods.values()},
    })


def package_assets(out, assets, client_sha, browser_models):
    curve = assets / "calibration.json"
    required = [curve, assets / "raw_scores.csv", assets / "score_tables.json", assets / D_MLP,
                *(assets / f"{model}.{ext}" for model in (D_ID, CM_ID) for ext in ("json", "parquet"))]
    if missing := [path.name for path in required if not path.is_file()]:
        raise ValueError(f"Missing Full P4 s1 release inputs under {assets}: {', '.join(missing)}. "
                         "Run python -m deploy.mma.h4c_release with the pinned D checkpoint.")
    cal = json.loads(curve.read_text())
    tables = json.loads((assets / "score_tables.json").read_text())
    if tables["calibration"] != digest(curve):
        raise ValueError("Score tables belong to a different Reform calibration")
    if (cal["anchor_manifest_sha256"] != digest(REFORM / "anchors.jsonl")
            or cal["raw_scores_sha256"] != digest(assets / "raw_scores.csv")):
        raise ValueError("H4c calibration does not match its Reform anchors")
    out.mkdir()
    methods = {"Sunny": {"id": "SunnyRework", "knots": cal["methods"]["Sunny"]["calibration"]}}
    checkpoint_sha = cal["raw_score_inputs_sha256"]["D_checkpoint"]
    if checkpoint_sha not in (CHECKPOINT_SHA, EXT5_CHECKPOINT_SHA):
        raise ValueError("The calibration was produced with an unsupported D checkpoint")
    encoders = encoder_identities(checkpoint_sha)
    for method, model, column_names in (("DCR", D_ID, D_FEATURES), ("CM3P_ext", CM_ID, CM_FEATURES)):
        head = assets / f"{model}.json"
        head_sha = digest(head)
        if cal["raw_score_inputs_sha256"][f"{model}_head"] != head_sha:
            raise ValueError(f"Head does not match the {method} calibration")
        params = json.loads(head.read_text())
        if params["features"] != column_names:
            raise ValueError(f"Invalid {method} feature order")
        entry = cal["methods"][method]
        if method == "CM3P_ext":
            entry = entry["models"][model]
        if entry["model_id"] != model:
            raise ValueError(f"Calibration belongs to a different head: {method}")
        table_path = assets / f"{model}.parquet"
        if tables[model] != digest(table_path):
            raise ValueError(f"Score table does not match its release inputs: {method}")
        rows = pd.read_parquet(table_path).set_index(["beatmap_id", "checksum"],
                                                    verify_integrity=True)["score"]
        methods[method] = {"id": f"{model}:{head_sha[:16]}", "model": model,
                           "parameters": params, "count": len(rows), "knots": entry["calibration"],
                           "encoder": encoders[method], "scores": score_table(out, model, rows.to_dict())}
    browser = json.loads((browser_models / "d-browser.json").read_text())
    if browser["checkpoint"] != checkpoint_sha:
        raise ValueError("Browser model belongs to a different DCR checkpoint")
    for key, name in (("window", "d-window-int8.onnx"), ("rank", "d-rank.onnx")):
        model = browser["models"][key]
        path = browser_models / name
        if model["path"] != name or model["sha256"] != digest(path):
            raise ValueError(f"DCR browser model checksum failed: {name}")
        shutil.copyfile(path, out / name)
    methods["DCR"]["browser_encoder"] = {"contract": browser["contract"], **browser["models"]}
    mlp = assets / D_MLP
    if tables[D_MLP] != digest(mlp):
        raise ValueError("D rank head does not match the release assets")
    manifest_for(out, methods, curve, client_sha, "full-p4-s1-ext5-browser")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HEADS)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--full", action="store_true",
                        help="Also score whitelist charts outside the published D validation and test exports")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    prepare_assets(args.out, args.checkpoint, args.device, args.batch_size, args.full)


if __name__ == "__main__":
    main()
