#!/usr/bin/env bash
#SBATCH --job-name=tabpfn-meta
#SBATCH --partition=gpu-node-mig
#SBATCH --gres=gpu:1g.33gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%A_%a.out
# One line of a file = one call of a tabpfnseg.meta module (cache | train | evaluate). Submit with
#   sbatch --array=1-3%1 slurm/meta.sbatch slurm/sweeps/meta_x.txt
# On an H200:  sbatch -p gpu-node --gres=gpu:1 --exclude=node101 ...
# Submit through slurm/meta_submit.sh: the code runs from a frozen worktree of one commit (CODE), so a later pull never
# changes a queued job. Caches and results are written to the directory the job was submitted from.
# Data, weights and the environment come from the main checkout (BASE), nothing is copied.
BASE=${BASE:-$HOME/tabpfnseg}
export VENV=${VENV:-$BASE/.venv} TABPFNSEG_DATA=${TABPFNSEG_DATA:-$BASE/datasets}
export HF_HOME=${HF_HOME:-$BASE/checkpoints/hf} TABPFN_MODEL_CACHE_DIR=${TABPFN_MODEL_CACHE_DIR:-$BASE/checkpoints/tabpfn}
export REPO=${SLURM_SUBMIT_DIR:?}
CODE=${CODE:-$REPO}
[ -f "$CODE/$1" ] || { echo "no job list $CODE/$1 (path from the repository root, e.g. slurm/sweeps/meta_x.txt)" >&2; exit 1; }
# EXTRA: more arguments for every line. MODULES: runtime libraries of compiled extensions (SegPFN's CRF); PAR: lines of the list that run at the same time
# SIDE: a second list on the same GPU, at the same time, in another environment (SIDE_VENV, SIDE_MODULES, SIDE_PAR, SIDE_THREADS)
SIDE_PID=none
if [ -n "${SIDE:-}" ]; then                  # before the modules and the environment of the main list are loaded
  mkdir -p logs
  env -u SIDE VENV="$SIDE_VENV" MODULES="${SIDE_MODULES:-}" PAR="${SIDE_PAR:-1}" THREADS="${SIDE_THREADS:-4}" \
    bash "$CODE/slurm/meta.sbatch" "$SIDE" </dev/null >"logs/side-${SLURM_JOB_ID:-local}.log" 2>&1 &
  SIDE_PID=$!
fi
if [ -n "${MODULES:-}" ]; then
  if ! type module >/dev/null 2>&1; then       # a step of a running job (meta_overlap.sh) has no login shell
    source /opt/ohpc/admin/lmod/lmod/init/bash
    export MODULEPATH=/opt/ohpc/pub/modulefiles:/opt/easybuild/modules/all
  fi
  module load $MODULES
fi
source "$CODE/slurm/common.sh"
export PYTHONPATH="$CODE${EXTRA_PATH:+:$EXTRA_PATH}"   # EXTRA_PATH: a folder with packages that go before those of the environment
FREE=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9)
echo "free disk: ${FREE} GB, commit $(git -C "$CODE" rev-parse --short HEAD)"
[ "$FREE" -ge 550 ] || { echo "less than 550 GB free: stop" >&2; exit 1; }
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then LINES=$SLURM_ARRAY_TASK_ID; else LINES=$(seq "$(grep -c . "$CODE/$1")"); fi
FAILED=$(mktemp)
run_line() {
  LINE=$(sed -n "${1}p" "$CODE/$2")
  [ -n "$LINE" ] || { echo "$1" >> "$FAILED"; echo "Error: $2 has no line $1" >&2; return; }
  echo "[$(date)] line $1 ARGS: $LINE"
  # -P: import from CODE, not from the current directory. Finished arms and trainings are skipped, so a restart is safe
  eval "python -P -m tabpfnseg.meta.$LINE ${EXTRA:-}" </dev/null || { echo "$1" >> "$FAILED"; echo "Error: line $1 failed" >&2; }
}
for i in $LINES; do                          # without --array: the whole list on one GPU, PAR lines at a time (default 1)
  while [ "$(jobs -rp | grep -cvx "$SIDE_PID")" -ge "${PAR:-1}" ]; do wait -n || true; done
  run_line "$i" "$1" &
done
[ "$SIDE_PID" = none ] || wait "$SIDE_PID" || echo side >> "$FAILED"
wait
[ ! -s "$FAILED" ] || { echo "failed lines: $(sort -n "$FAILED" | xargs)" >&2; exit 1; }
