#!/bin/bash
# Submit the four (role, seed) arms of E1a to the A800 partition.
set -eo pipefail
cd "$HOME/DCR"
SB=/opt/slurm/bin/sbatch
for s in 1 2; do
  for r in l128 l512; do
    $SB --export=ALL,ROLE=$r,SEED=$s scripts/slurm/radius_seed.slurm
  done
done
/opt/slurm/bin/squeue -u "$(whoami)" -o "%j|%P|%t|%D|%N|%Z"
