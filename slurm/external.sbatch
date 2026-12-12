#!/usr/bin/env bash
#SBATCH --job-name=tabpfnseg-external
#SBATCH --partition=gpu-node
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
# Short default time limit (2 h) so Slurm can backfill these jobs into gaps; pass --time=... for longer runs.
# Run an official baseline driver on exported episodes, e.g.
#   sbatch slurm/external.sbatch external/.venv-frost python scripts/drivers/run_official.py --method frost --repo ... 
# First argument: the virtualenv to use (the baseline's own requirements), the rest: the command.
set -euo pipefail
# optional: MODULES="GCCcore/13.3.0 CUDA/12.6.0" sbatch slurm/external.sbatch ...  (runtime libs of compiled extensions)
if [ -n "${MODULES:-}" ]; then module load $MODULES; fi
VENV=$1; shift
source "$VENV/bin/activate"
echo "CMD: $*"
"$@"
