#!/bin/bash
# One-line state summary for the radius experiment watcher.
cd "$HOME/DCR" 2>/dev/null || exit 1
R=results/s512l_attention_radius_20261205
gr=0; gp=0; lr=0
for id in 14369291 14370433; do
  st=$(/opt/slurm/bin/squeue -h -j "$id" -o '%T' 2>/dev/null | head -1)
  if [ -n "$st" ]; then gp=1; fi
  if [ "$st" = "RUNNING" ]; then gr=1; fi
  if [ "$st" = "RUNNING" ] && [ "$id" = "14370433" ]; then lr=1; fi
done
f() { if [ -f "$1" ]; then echo 1; else echo 0; fi; }
lastval() {
  if [ -f "$1" ]; then
    n=$(grep -c 'VAL epoch=' "$1" 2>/dev/null || true)
    echo "${n:-0}"
  else echo -1; fi
}
E128=$(lastval logs/pretrain_l128.log)
E512=$(lastval logs/pretrain_l512.log)
CPU_RUN=0; CPU_PRE=0
cst=$(/opt/slurm/bin/squeue -h -j 14373692 -o '%T' 2>/dev/null | head -1)
if [ -n "$cst" ]; then CPU_PRE=1; fi
if [ "$cst" = "RUNNING" ]; then CPU_RUN=1; fi
echo "GPU_RUNNING=$gr GPU_PRESENT=$gp L128_RUN=$lr CHECKS=$(f $R/checks/checks.json) DONE_L128=$(f $R/DONE_l128) DONE_L512=$(f $R/DONE_l512) PLAN=$(f $R/epoch_plan.json) CPU_RUNNING=$CPU_RUN CPU_PRESENT=$CPU_PRE CPU_JOB=$(f $R/DONE_CPU) CODE_READY=$(f $R/CODE_READY) E128=$E128 E512=$E512 SUM_L128=$(f $R/pretrain/l128/s0/summary.json) SUM_L512=$(f $R/pretrain/l512/s0/summary.json)"
