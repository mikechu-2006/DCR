#!/usr/bin/env bash
#SBATCH --job-name=rf15
#SBATCH --partition=emergency_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --gres=gpu:a800:1
#SBATCH --time=00:55:00
#SBATCH --array=0-23%3
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
i="${SLURM_ARRAY_TASK_ID:?}"
[[ "$i" =~ ^([0-9]|1[0-9]|2[0-3])$ ]] || exit 2
seed=$((i % 3))
arms=(S M L XL H16 R16 H60 R60)
arm=${arms[i/3]}
echo "$(date -Iseconds) $(hostname) seed=$seed arm=$arm"
p="${DCR_PYTHON:-$PWD/env/bin/python}"
case "${1:-full}" in
 warm)
   [[ "$arm" == S ]] || exit 2
   "$p" -B scripts/cnn_rf_train.py --seed "$seed" --arm S --stage warm
   ;;
 full)
   "$p" -B scripts/cnn_rf_train.py --seed "$seed" --arm "$arm" --stage both
   "$p" -B scripts/cnn_rf_diagnostics.py --seed "$seed" --arm "$arm"
   ;;
 *) exit 2 ;;
esac
