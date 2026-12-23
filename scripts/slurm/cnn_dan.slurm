#!/usr/bin/env bash
#SBATCH --job-name=cnn-dan04
#SBATCH --partition=emergency_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --gres=gpu:a800:1
#SBATCH --time=00:55:00
#SBATCH --array=0-5%3
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
i="${SLURM_ARRAY_TASK_ID:?}"
[[ "$i" =~ ^[0-5]$ ]] || exit 2
seed=$((i % 3))
power=2
if (( i < 3 )); then
    arms=(base od_head od_input od_both)
else
    arms=(no_bpm no_beat no_bar no_phase no_tempo)
fi
echo "$(date -Iseconds) $(hostname) seed=$seed power=$power arms=${arms[*]}"
"${DCR_PYTHON:-$PWD/env/bin/python}" -B scripts/cnn_dan_train.py --seed "$seed" --power "$power" --arms "${arms[@]}"
