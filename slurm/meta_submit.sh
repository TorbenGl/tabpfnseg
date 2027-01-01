#!/usr/bin/env bash
# Submit lines of a job list from a frozen worktree of origin/meta-train. Run in ~/tabpfnseg_meta on the login node:
#   bash slurm/meta_submit.sh slurm/sweeps/meta_x.txt 1-3%1 [more sbatch options]      -> prints the job id
#   RANGE = all: one job that runs every line of the list one after the other
# (first time, or for a newer version: git show origin/meta-train:slurm/meta_submit.sh | bash -s -- ...)
set -euo pipefail
LIST=$1 RANGE=$2; shift 2
git fetch -q origin
SHA=$(git rev-parse --short origin/meta-train)
CODE=$HOME/tabpfnseg_meta_code/$SHA
[ -d "$CODE" ] || git worktree add -q --detach "$CODE" "$SHA"
[ -f "$CODE/$LIST" ] || { echo "no job list $LIST in $SHA" >&2; exit 1; }
mkdir -p logs
ARRAY=(--array="$RANGE"); [ "$RANGE" != all ] || ARRAY=()
sbatch --parsable "${ARRAY[@]}" --export=ALL,CODE="$CODE" "$@" "$CODE/slurm/meta.sbatch" "$LIST"
