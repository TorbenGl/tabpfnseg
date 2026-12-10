#!/usr/bin/env bash
#SBATCH --job-name=tabpfnseg-external
#SBATCH --partition=gpu-node
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# Run an official baseline driver on exported episodes, e.g.
#   sbatch slurm/external.sbatch external/.venv-frost python scripts/drivers/run_official.py --method frost --repo ... 
# First argument: the virtualenv to use (the baseline's own requirements), the rest: the command.
set -euo pipefail
VENV=$1; shift
source "$VENV/bin/activate"
echo "CMD: $*"
"$@"
