#!/usr/bin/env bash
#SBATCH --job-name=tabpfnseg-imp
#SBATCH --partition=gpu-node
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Permutation importance of the feature columns (scripts/feature_importance.py), validation data only.
#   sbatch slurm/importance.sbatch <arguments for scripts/feature_importance.py>
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
python scripts/feature_importance.py "$@"
