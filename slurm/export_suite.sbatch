#!/usr/bin/env bash
#SBATCH --job-name=tabpfnseg-export
#SBATCH --partition=compute-node
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
# Preparation job (compute node, CPU): export the episodes for the official baselines, then submit them
# (slurm/external_suite.sh does both). Same arguments as external_suite.sh:
#   sbatch slurm/export_suite.sbatch <dataset> <split> <episodes> <limit> <shots...>
#   sbatch slurm/export_suite.sbatch aqb_suim val 300 300 1 5
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/tabpfnseg}"
export TABPFNSEG_DATA=${TABPFNSEG_DATA:-$PWD/datasets}
bash "slurm/${SUITE:-external_suite.sh}" "$@"
