#!/usr/bin/env bash
#SBATCH --job-name=tabpfnseg-crf
#SBATCH --partition=compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
# Dense CRF before / after from saved patch-grid scores (CPU only, no GPU needed).
#   sbatch slurm/crf_eval.sbatch 'results_probs/fss1000_val_*'
# The quotes matter: the job expands the pattern itself (so it sees runs that finished after submission).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/tabpfnseg}"
module load GCCcore/14.3.0          # SimpleCRF was built with it (GLIBCXX)
source .venv/bin/activate
PATTERN=${1:-results_probs/fss1000_val_*}
echo "runs: $PATTERN"
python scripts/crf_eval.py $PATTERN
python scripts/aggregate.py "$(dirname "$PATTERN")" --out "$(dirname "$PATTERN")/table.md" | cut -d'|' -f2,4
