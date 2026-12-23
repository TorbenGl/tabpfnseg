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
# Data, weights and the environment come from the main checkout (BASE), nothing is copied. PYTHONPATH makes sure
# this checkout's code runs, because BASE's package is installed in that environment.
BASE=${BASE:-$HOME/tabpfnseg}
export VENV=${VENV:-$BASE/.venv} TABPFNSEG_DATA=${TABPFNSEG_DATA:-$BASE/datasets}
export HF_HOME=${HF_HOME:-$BASE/checkpoints/hf} TABPFN_MODEL_CACHE_DIR=${TABPFN_MODEL_CACHE_DIR:-$BASE/checkpoints/tabpfn}
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
export PYTHONPATH="$REPO"
FREE=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9)
echo "free disk: ${FREE} GB, commit $(git rev-parse --short HEAD)"
[ "$FREE" -ge 550 ] || { echo "less than 550 GB free: stop" >&2; exit 1; }
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "ARGS: $LINE"
eval "python -m tabpfnseg.meta.$LINE"
