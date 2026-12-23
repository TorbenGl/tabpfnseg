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
source "$CODE/slurm/common.sh"
export PYTHONPATH="$CODE"
FREE=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9)
echo "free disk: ${FREE} GB, commit $(git -C "$CODE" rev-parse --short HEAD)"
[ "$FREE" -ge 550 ] || { echo "less than 550 GB free: stop" >&2; exit 1; }
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$CODE/$1")
echo "ARGS: $LINE"
eval "python -P -m tabpfnseg.meta.$LINE"   # -P: import from CODE, not from the current directory
