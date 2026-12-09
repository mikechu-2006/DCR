#!/usr/bin/env bash
# Retry submitting the HPC rate_mix job until Slurm accepts it, then wait for it.
# Slurm was refusing submissions with AssocGrpSubmitJobsLimit (account-wide submit
# cap, 2600+ jobs queued under the shared root account).
set -uo pipefail
HOST=aiaa3111_l01_008@hpc2login.hpc.hkust-gz.edu.cn
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=60 -o ServerAliveCountMax=20"
ATTEMPTS=${ATTEMPTS:-18}
SLEEP_S=${SLEEP_S:-600}
for i in $(seq 1 "$ATTEMPTS"); do
  out=$(timeout 90 $SSH "$HOST" "export PATH=/opt/slurm/bin:\$PATH; cd \$HOME/DCR && sbatch scripts/slurm/rate_mix.slurm" 2>&1)
  if printf "%s" "$out" | grep -q "Submitted batch job"; then
    job=$(printf "%s" "$out" | awk "{print \$4}")
    echo "SUBMITTED $job $(date -Is)"
    timeout 86400 $SSH "$HOST" "export PATH=/opt/slurm/bin:\$PATH; while squeue -h -j $job 2>/dev/null | grep -q .; do sleep 60; done; echo ---OUT; tail -45 \$HOME/DCR/logs/rate_mix-$job.out; echo ---LOG; tail -25 \$HOME/DCR/results/l512_rate_pretrain/logs/train_rate_mix-$job.log 2>/dev/null; echo ---CKPT; ls -l \$HOME/DCR/results/l512_rate_pretrain/rate_mix/checkpoints 2>/dev/null | tail -8; echo ---STATUS; cat \$HOME/DCR/results/l512_rate_pretrain/rate_mix/status.json 2>/dev/null"
    exit 0
  fi
  echo "ATTEMPT $i FAILED $(date -Is): $(printf "%s" "$out" | tail -2)"
  sleep "$SLEEP_S"
done
echo "GAVE_UP $(date -Is)"
