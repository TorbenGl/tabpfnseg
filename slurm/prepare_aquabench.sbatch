#!/usr/bin/env bash
#SBATCH --job-name=tabpfnseg-aqbprep
#SBATCH --partition=compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
# Preparation job (compute node, CPU): AQUABENCH HF parquet copy -> datasets/aquabench (PNG + pairs.tsv), then
# the number of (query image, class) episodes per config / split / shots under the episode protocol v0.
#   sbatch slurm/prepare_aquabench.sbatch ~/datasets/unified
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
SRC=${1:?path to the AQUABENCH HF copy (contains _metadata/ and <cfg>/<split>/*.parquet)}
echo "source: $SRC"; ls "$SRC"; ls "$SRC/suim" "$SRC/suim/"* | head -20
python scripts/prepare_aquabench.py "$SRC" "$TABPFNSEG_DATA/aquabench"
python - <<'PY'
from tabpfnseg.data.datasets import AQUABENCH_CONFIGS, build_dataset
import os
root = os.environ["TABPFNSEG_DATA"]
print("config | split | classes | episodes (query pairs) | min supports per class")
for c in AQUABENCH_CONFIGS:
    for sp in ["val", "test"]:
        ds = build_dataset(f"aqb_{c}", root, sp)
        n = ds.num_images() if ds.classes else 0
        ms = min((len(ds.support_items[k]) for k in ds.classes), default=0)
        print(f"{c} | {sp} | {len(ds.classes)} | {n} | {ms}")
PY
