#!/bin/bash
# CPU pipeline for the paired S512-L attention-radius experiment.
#   STAGE=smoke   tiny local sanity run of the new entry points
#   STAGE=gate    round-1 A/B reproduction gate (also saves the B head weights)
#   STAGE=all     gate + readout matrix + mask-swap diagnostic + evaluation
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/s512l_attention_radius_20261205
POSTV2=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/post_v2/emb
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
STAGE=${STAGE:-all}
THREADS=${THREADS:-64}
mkdir -p "$ROOT/readout_legacy" "$ROOT/matrix" "$ROOT/eval" "$ROOT/mask_swap" logs
echo "[cpu-radius] stage=$STAGE host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date +%F' '%T)"
if [ "$STAGE" = "all" ]; then
  echo "[cpu-radius] waiting for both GPU arms to finish (DONE markers), max 60 min"
  for i in $(seq 1 120); do
    if [ -f "$ROOT/DONE_l128" ] && [ -f "$ROOT/DONE_l512" ]; then break; fi
    sleep 30
  done
  if [ ! -f "$ROOT/DONE_l128" ] || [ ! -f "$ROOT/DONE_l512" ]; then
    echo "[cpu-radius] ERROR: GPU DONE markers missing after wait"; exit 3
  fi
  echo "[cpu-radius] GPU arms done, epoch plan:"; cat "$ROOT/epoch_plan.json"
fi

if [ "$STAGE" = "post" ]; then
  E=$($PY -c "import json;print(json.load(open('$ROOT/epoch_plan.json'))['E'])")
  MAIN_EP=$(printf "ep%02d" "$E")
  $PY -c "import json;json.dump({'l128':'$MAIN_EP','l512':'$MAIN_EP'},open('$ROOT/epoch_plan_eval.json','w'),indent=2)"
  echo "[cpu-radius] post stage: mask-swap scores + eval, E=$E main=$MAIN_EP $(date +%T)"
  $PY scripts/radius_mask_swap_eval.py --legacy-dir "$ROOT/readout_legacy" \
    --emb-l128 "$POSTV2" --emb-l512 "$ROOT/emb/mask_swap_old_l512" \
    --out "$ROOT/mask_swap" 2>&1 | tee logs/radius_mask_swap.log
  $PY - <<'PY'
import pandas as pd
from pathlib import Path
R = Path("results/s512l_attention_radius_20261205/mask_swap")
for tag in ("l128", "l512"):
    parts = [pd.read_parquet(R / tag / f"ensemble_scores_{s}.parquet")
             for s in ("val", "test")]
    pd.concat(parts, ignore_index=True).to_parquet(R / f"{tag}_scores.parquet",
                                                   index=False)
    print(tag, "flat scores", sum(len(p) for p in parts))
PY
  $PY scripts/paired_bootstrap_scores.py --split-table "$SPLIT" \
    --score l128="$ROOT/mask_swap/l128/ensemble_scores_val.parquet,$ROOT/mask_swap/l128/ensemble_scores_test.parquet" \
    --score l512="$ROOT/mask_swap/l512/ensemble_scores_val.parquet,$ROOT/mask_swap/l512/ensemble_scores_test.parquet" \
    --ref l128 --reps 2000 --out "$ROOT/mask_swap/bootstrap.json" 2>&1 | tail -5
  $PY scripts/eval_radius_depth.py --matrix-root "$ROOT/matrix" \
    --epochs-json "$ROOT/epoch_plan_eval.json" \
    --manifest data/processed/full_chart_segments.parquet \
    --val-unseen-ids data/processed/full_chart_val_unseen_ids.txt \
    --mask-swap-dir "$ROOT/mask_swap" \
    --out-dir "$ROOT/eval" --reps 2000 2>&1 | tee logs/radius_eval.log
  echo "[cpu-radius] post DONE $(date +%F' '%T)"
  exit 0
fi

if [ "$STAGE" = "smoke" ]; then
  echo "[cpu-radius] smoke: init + tiny pretrain + epoch plan"
  $PY scripts/make_radius_init.py --out "$ROOT/smoke/init.pt" --seed 0 2>&1 | tail -5
  $PY - <<'PY'
import pandas as pd
m = pd.read_parquet("data/processed/full_chart_segments.parquet")
fit = m[(m.pretrain_split == "fit") & (m.n_tokens < 2000)].head(6)
val = m[(m.pretrain_split == "val") & (m.n_tokens < 2000)].head(3)
out = pd.concat([fit, val])
out.to_parquet("results/s512l_attention_radius_20261205/smoke/manifest_small.parquet")
print("smoke manifest rows:", len(out), out.groupby("pretrain_split").size().to_dict())
PY
  $PY scripts/pretrain_full_chart_radius.py --arm s512l --upper-window 128 \
    --manifest "$ROOT/smoke/manifest_small.parquet" \
    --out-dir "$ROOT/smoke/pretrain" --init-ckpt "$ROOT/smoke/init.pt" \
    --epochs 1 --schedule-epochs 1 --batch-size 1 --grad-accum 1 \
    --num-workers 0 --device cpu --no-bf16 --dropout 0.0 --max-hours 0.5 \
    --smoke-forward 2>&1 | tail -25
  mkdir -p "$ROOT/smoke/fake/pretrain/l128/s0" "$ROOT/smoke/fake/pretrain/l512/s0"
  $PY - <<'PY'
import json
from pathlib import Path
r = Path("results/s512l_attention_radius_20261205/smoke/fake/pretrain")
for role, uw, stop, last in (("l128", 128, 2, 4), ("l512", 512, 3, 4)):
    s = {"upper_window": uw, "stop_epoch": stop, "last_epoch": last,
         "best_epoch": min(stop, last), "best_val": 0.1, "elapsed_s": 1.0}
    (r / role / "s0" / "summary.json").write_text(json.dumps(s))
PY
  $PY scripts/radius_epoch_plan.py --root "$ROOT/smoke/fake" --wait-minutes 0.1 2>&1 | tail -3
  cat "$ROOT/smoke/fake/epoch_plan.json"
  echo "[cpu-radius] smoke DONE"
  exit 0
fi

# ---------------------------------------------------------------- round-1 gate
if [ ! -f "$ROOT/readout_legacy/gate.json" ]; then
  echo "[cpu-radius] gate: rerun round-1 A/B on post_v2 (saves B heads)"
  $PY scripts/fit_readout_arms.py --emb-dir "$POSTV2" --out-dir "$ROOT/readout_legacy" \
    --arms A,B --lam-grid 1e-4,1e-3 --max-pairs 2000000 --maxiter 100 \
    --device cpu --seeds 0,1,2 --epochs 40 --batch-pairs 8192 --lr 1e-3 --wd 1e-4 \
    2>&1 | tee logs/radius_gate.log
  $PY - <<'PY'
import json
from pathlib import Path
R = Path("results/s512l_attention_radius_20261205/readout_legacy")
exp = {"A": 0.5699968, "B_s0": 0.5503864, "B_s1": 0.556072, "B_s2": 0.546383,
       "B_ens": 0.5467386}
got = {"A": json.load(open(R / "A" / "metrics.json"))["test"]["record"]}
for s in (0, 1, 2):
    got[f"B_s{s}"] = json.load(open(R / "B" / f"metrics_seed{s}.json"))["test"]["record"]
got["B_ens"] = json.load(open(R / "B" / "metrics_ensemble.json"))["test"]["record"]
gate = {k: {"expected": exp[k], "got": got[k], "diff": got[k] - exp[k],
            "ok": abs(got[k] - exp[k]) < 1e-5} for k in exp}
out = {"gate": gate, "pass": all(v["ok"] for v in gate.values())}
(R / "gate.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
raise SystemExit(0 if out["pass"] else 1)
PY
fi

if [ "$STAGE" = "gate" ]; then echo "[cpu-radius] gate stage done"; exit 0; fi

# ------------------------------------------------------------ readout matrix
# Main protocol (A/B/BD3/BD3z x 3 seeds) at the shared comparison epoch E only:
# that is the pre-registered same-budget comparison.  A light A/B curve at a few
# earlier epochs gives the ranking-val-vs-epoch diagnostic.
if [ ! -f "$ROOT/matrix/results.json" ]; then
  E=$($PY -c "import json;print(json.load(open('$ROOT/epoch_plan.json'))['E'])")
  MAIN_EP=$(printf "ep%02d" "$E")
  echo "[cpu-radius] matrix main epoch=$MAIN_EP threads=$THREADS"
  $PY scripts/fit_radius_readout_matrix.py --emb-root "$ROOT/emb" \
    --radii l128,l512 --epochs "$MAIN_EP" --out-dir "$ROOT/matrix" \
    --threads "$THREADS" --max-pairs 2000000 --seeds 0,1,2 \
    2>&1 | tee logs/radius_matrix.log
fi
if [ ! -f "$ROOT/matrix_curve/results.json" ]; then
  E=$($PY -c "import json;print(json.load(open('$ROOT/epoch_plan.json'))['E'])")
  CURVE=""
  for e in 1 3 5; do
    EE=$(printf "ep%02d" "$e")
    if [ "$e" -lt "$E" ] && [ -f "$ROOT/emb/l128/$EE/emb_val.npz" ] \
       && [ -f "$ROOT/emb/l512/$EE/emb_val.npz" ]; then
      CURVE="$CURVE$EE,"
    fi
  done
  CURVE=$(echo "$CURVE" | sed 's/,$//')
  if [ -n "$CURVE" ]; then
    echo "[cpu-radius] matrix curve epochs=$CURVE (A,B only)"
    $PY scripts/fit_radius_readout_matrix.py --emb-root "$ROOT/emb" \
      --radii l128,l512 --epochs "$CURVE" --arms A,B --out-dir "$ROOT/matrix_curve" \
      --threads "$THREADS" --max-pairs 2000000 --seeds 0,1,2 \
      2>&1 | tee logs/radius_matrix_curve.log
  fi
fi

# ---------------------------------------------------- old-ckpt mask-swap scores
if [ ! -f "$ROOT/mask_swap/metrics.json" ]; then
  echo "[cpu-radius] mask swap scores"
  $PY scripts/radius_mask_swap_eval.py --legacy-dir "$ROOT/readout_legacy" \
    --emb-l128 "$POSTV2" --emb-l512 "$ROOT/emb/mask_swap_old_l512" \
    --out "$ROOT/mask_swap" 2>&1 | tee logs/radius_mask_swap.log
  # flatten val+test scores per radius for scripts/eval_radius_depth.py
  $PY - <<'PY'
import pandas as pd
from pathlib import Path
R = Path("results/s512l_attention_radius_20261205/mask_swap")
for tag in ("l128", "l512"):
    parts = [pd.read_parquet(R / tag / f"ensemble_scores_{s}.parquet")
             for s in ("val", "test")]
    pd.concat(parts, ignore_index=True).to_parquet(R / f"{tag}_scores.parquet",
                                                   index=False)
    print(tag, "flat scores", sum(len(p) for p in parts))
PY
  $PY scripts/paired_bootstrap_scores.py --split-table "$SPLIT" \
    --score l128="$ROOT/mask_swap/l128/ensemble_scores_val.parquet,$ROOT/mask_swap/l128/ensemble_scores_test.parquet" \
    --score l512="$ROOT/mask_swap/l512/ensemble_scores_val.parquet,$ROOT/mask_swap/l512/ensemble_scores_test.parquet" \
    --ref l128 --reps 2000 --out "$ROOT/mask_swap/bootstrap.json" 2>&1 | tail -5
fi

# ---------------------------------------------------------------------- eval
E=$($PY -c "import json;print(json.load(open('$ROOT/epoch_plan.json'))['E'])")
$PY -c "import json;json.dump({'l128':'ep%02d'%$E,'l512':'ep%02d'%$E},open('$ROOT/epoch_plan_eval.json','w'),indent=2)"
echo "[cpu-radius] eval main epoch ep$(printf %02d $E)"
$PY scripts/eval_radius_depth.py --matrix-root "$ROOT/matrix" \
  --epochs-json "$ROOT/epoch_plan_eval.json" \
  --manifest data/processed/full_chart_segments.parquet \
  --val-unseen-ids data/processed/full_chart_val_unseen_ids.txt \
  --mask-swap-dir "$ROOT/mask_swap" \
  --out-dir "$ROOT/eval" --reps 2000 2>&1 | tee logs/radius_eval.log

echo "[cpu-radius] ALL DONE $(date +%F' '%T)"
date +%F' '%T > "$ROOT/DONE_CPU"
