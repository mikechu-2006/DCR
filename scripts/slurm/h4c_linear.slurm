#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-h4c-linear
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/d2v_e1_e3/linear_%j.out
#SBATCH -e logs/d2v_e1_e3/linear_%j.err
#
# FROZEN content probe for the E1/E3 plan A/B/C/D matrix (Linear arm).
# env ATTR=a19d|a20d  SEED=1
#  1) extract 512d content for every chart in the H4c split with the selected
#     ATTR checkpoint (full-window aggregation is inside extract.py);
#  2) fit the train-only linear probe exactly as behavior_h4_baselines.slurm;
#  3) export d_test.parquet / d_val.parquet under the 1m budget directory so
#     behavior_arm_eval.py can pair it with the behaviour arms.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=$HOME/.conda/envs/DCR/bin/python
ATTR="${ATTR:?set ATTR=a19d|a20d}"
SEED="${SEED:-1}"
case "$ATTR" in a19d) CFG=audio_style_a19.yaml ;; a20d) CFG=audio_style_a20.yaml ;; *) echo "bad ATTR"; exit 2 ;; esac
SPLIT=data/processed/step1_h4c_s$SEED.parquet
CONTENT=data/processed/chart_content_d2v_h4c_${ATTR}.parquet
IDS=data/processed/h4c_s${SEED}_charts.txt
WORK=runs/d2v_e1_e3/h4c/$ATTR/linear/s$SEED
OUT=runs/d2v_e1_e3/h4c/$ATTR/1m/Linear/s$SEED
mkdir -p "$WORK" "$OUT" logs/d2v_e1_e3
$PY - "$SPLIT" "$IDS" <<'PY'
import sys, pandas as pd
df = pd.read_parquet(sys.argv[1])
ids = sorted(int(x) for x in df.beatmap_id.unique())
open(sys.argv[2], "w").write("\n".join(map(str, ids)) + "\n")
print("[linear] charts", len(ids))
PY
if [ ! -f "$CONTENT" ]; then
  echo "[$(date +%H:%M:%S)] extract content"
  PYTHONPATH=data2vec_main $PY -m d2v_main.extract \
    --config "data2vec_main/configs/$CFG" \
    --ckpt "runs/d2v_e1_e3/h4c/pretrain/$ATTR/checkpoints/last.pt" \
    --ids-file "$IDS" --osu-dir data/osu_cache --device cuda \
    --batch-size 32 --num-workers 6 --out "$CONTENT" --tag "d2v_h4c_$ATTR"
else
  echo "[linear] reuse $CONTENT"
fi
echo "[$(date +%H:%M:%S)] fit linear probe"
$PY scripts/step2_cm3p_rank.py --in "$SPLIT" --content-path "$CONTENT" \
  --content-col embedding --model linear --extra-signals '' \
  --lam 1e-3 --val-frac 0 --seed 0 --threads 8 --name h4c_linear \
  --out-signals "$WORK/signals.parquet" --out-json "$WORK/train.json"
echo "[$(date +%H:%M:%S)] export d_test/d_val"
$PY - "$SPLIT" "$WORK/signals.parquet" "$OUT" <<'PY'
import sys, json
from pathlib import Path
import pandas as pd
split, signals, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
df = pd.read_parquet(split)
sig = pd.read_parquet(signals)
col = [c for c in sig.columns if c != "beatmap_id"][0]
sig = sig.rename(columns={col: "d"})
out.mkdir(parents=True, exist_ok=True)
meta = {"signal": col, "split": split, "source": str(signals)}
for name, split_name in (("d_test", "test"), ("d_val", "val")):
    ids = set(int(x) for x in df.loc[df.split == split_name, "beatmap_id"].unique())
    part = sig[sig.beatmap_id.isin(ids)].sort_values("beatmap_id")
    if part.empty:
        raise SystemExit(f"empty {name}: no scored {split_name} charts")
    if not part.d.notna().all() or not part.d.map(lambda x: abs(float(x)) != float("inf")).all():
        raise SystemExit(f"{name}: non-finite d")
    part.to_parquet(out / f"{name}.parquet", index=False)
    meta[f"n_{name}"] = int(len(part))
(out / "linear_metrics.json").write_text(json.dumps(meta, indent=1) + "\n")
print("[linear]", meta)
PY
echo "[$(date +%H:%M:%S)] LINEAR_DONE"
