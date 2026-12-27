#!/usr/bin/env bash
# Run a job list as a second process inside one of my own running jobs, on the GPU it already holds.
# In ~/tabpfnseg_meta on the login node, inside tmux (the step ends with the terminal, and with the job).
# Not with bash -l: a login shell does not return there.
#   [VENV=..] [MODULES=..] [PAR=n] [EXTRA="--limit 20"] bash <code>/slurm/meta_overlap.sh JOBID LIST
set -euo pipefail
JOB=$1 LIST=$2
export CODE; CODE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p logs
export SLURM_SUBMIT_DIR=$PWD                  # sbatch sets it, srun does not
LOG=logs/overlap-$JOB-$(basename "$LIST" .txt)${EXTRA:+-extra}.log
srun --overlap --jobid="$JOB" --ntasks=1 bash "$CODE/slurm/meta.sbatch" "$LIST" </dev/null >"$LOG" 2>&1 && echo "EXIT 0" >>"$LOG" || echo "EXIT $?" >>"$LOG"
