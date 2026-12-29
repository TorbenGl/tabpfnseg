#!/usr/bin/env bash
#SBATCH --job-name=tabpfn-meta-segpfn
#SBATCH --partition=gpu-node-mig
#SBATCH --gres=gpu:1g.33gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --array=1-9%2
#SBATCH --output=logs/%x-%A_%a.out
# Full SegPFN (official code) on the episodes of our second evaluation (--seed 1), one dataset per array task.
# Submit from ~/tabpfnseg_meta:  CODE=~/tabpfnseg_meta_code/<sha> sbatch --export=ALL,CODE slurm/segpfn_new_episodes.sbatch
# It reads the episode files of tabpfnseg.meta.evaluate (./episodes), so both methods see the same images. Restart is safe.
set -euo pipefail
BASE=${BASE:-$HOME/tabpfnseg} SHOTS=${SHOTS:-1} OUT=${OUT:-$PWD/external_s1}
export TABPFNSEG_DATA=${TABPFNSEG_DATA:-$BASE/datasets} OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TABPFN_NO_BROWSER=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TABPFN_MODEL_CACHE_DIR=${TABPFN_MODEL_CACHE_DIR:-$BASE/checkpoints/tabpfn} HF_HOME=${HF_HOME:-$BASE/checkpoints/hf}
SETS=(deepfish:56 l4s:100 suim:300 trashcan:300 uiis10k:300 coralscapes:300 cou:300 liaci:300 seaclear:300)
IFS=: read -r D N <<< "${SETS[$((SLURM_ARRAY_TASK_ID - 1))]}"
DIR=$OUT/aqb_${D}_val_${SHOTS}shot
[ -f "episodes/aqb_${D}_val_${SHOTS}shot_seed1_n$N.json" ] || { echo "no episode file of our evaluation for $D" >&2; exit 1; }
ARGS="--dataset aqb_$D --split val --purpose tune --episodes $N --limit $N --shots $SHOTS --seed 1 --episode_dir episodes"
[ -f "$DIR/episodes.json" ] || "$BASE/.venv/bin/python" "$CODE/scripts/external_baseline.py" export $ARGS --out_dir "$DIR"
set +u                                       # the module scripts use unset variables
if ! type module >/dev/null 2>&1; then       # submitted from a shell without the module command (as in meta.sbatch)
  source /opt/ohpc/admin/lmod/lmod/init/bash
  export MODULEPATH=/opt/ohpc/pub/modulefiles:/opt/easybuild/modules/all
fi
( module load GCCcore/14.3.0 CUDA/13.1.0; source "$BASE/external/.venv-segpfn/bin/activate"; set -u
  python "$CODE/scripts/drivers/run_official.py" --method segpfn --repo "$BASE/external/SegPFN" --segpfn_mode full \
    --episodes "$DIR/episodes.json" --pred_dir "$DIR/pred_segpfn_full" )
set -u
"$BASE/.venv/bin/python" "$CODE/scripts/external_baseline.py" score $ARGS --pred_dir "$DIR/pred_segpfn_full" \
  --out results_external_confirm --external_method segpfn_full --name "aqb_${D}_val_${SHOTS}shot_s1_segpfn_full_official"
