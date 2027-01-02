#!/usr/bin/env bash
#SBATCH --job-name=tabpfn-meta-official
#SBATCH --partition=gpu-node-mig
#SBATCH --gres=gpu:1g.33gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
# Official code of another method on the episodes of our own evaluation, all 9 datasets, or one with --array.
# METHOD: segpfn (full) | adaptive ("Where to Cut?"). SEED: 0 = first episodes, 1 = new episodes. SHOTS: 1 | 5
# SPLIT: val | test (test only for the final scores of a frozen method)
# Submit from ~/tabpfnseg_meta:  CODE=~/tabpfnseg_meta_code/<sha> METHOD=adaptive SEED=1 sbatch --export=ALL slurm/official_episodes.sbatch
# It reads the episode files of tabpfnseg.meta.evaluate (./episodes), so both methods see the same images. Restart is safe.
set -euo pipefail
BASE=${BASE:-$HOME/tabpfnseg} SHOTS=${SHOTS:-1} SEED=${SEED:-1} METHOD=${METHOD:-segpfn} SPLIT=${SPLIT:-val}
PURPOSE=tune; [ "$SPLIT" != test ] || PURPOSE=report
OUT=${OUT:-$PWD/external_s$SEED}
export TABPFNSEG_DATA=${TABPFNSEG_DATA:-$BASE/datasets} OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TABPFN_NO_BROWSER=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TABPFN_MODEL_CACHE_DIR=${TABPFN_MODEL_CACHE_DIR:-$BASE/checkpoints/tabpfn} HF_HOME=${HF_HOME:-$BASE/checkpoints/hf}
SETS=(aqb_deepfish:56 aqb_l4s:100 aqb_suim:300 aqb_trashcan:300 aqb_uiis10k:300 aqb_coralscapes:300 aqb_cou:300 aqb_liaci:300 aqb_seaclear:300)
[ -z "${ONLY:-}" ] || SETS=($ONLY)             # ONLY="fss1000:600:300": dataset, episodes in the file, how many of them to run
[ -z "${SLURM_ARRAY_TASK_ID:-}" ] || SETS=("${SETS[$((SLURM_ARRAY_TASK_ID - 1))]}")
case $METHOD in
  segpfn) NAME=segpfn_full VENV=.venv-segpfn ARGS_M="--repo $BASE/external/SegPFN --segpfn_mode full" ;;
  adaptive) NAME=adaptive VENV=.venv-frost
    ARGS_M="--repo $BASE/external/adaptive-cut --ckpt $BASE/external/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth" ;;
  *) echo "unknown METHOD $METHOD" >&2; exit 1 ;;
esac
one_set() (
  set -euo pipefail                          # this function runs in a subshell of its own
  IFS=: read -r D N L <<< "$1"
  L=${L:-$N}
  DIR=$OUT/${D}_${SPLIT}_${SHOTS}shot
  [ -f "episodes/${D}_${SPLIT}_${SHOTS}shot_seed${SEED}_n$N.json" ] || { echo "no episode file of our evaluation for $D" >&2; exit 1; }
  ARGS="--dataset $D --split $SPLIT --purpose $PURPOSE --episodes $N --limit $L --shots $SHOTS --seed $SEED --episode_dir episodes"
  [ -f "$DIR/episodes.json" ] || "$BASE/.venv/bin/python" "$CODE/scripts/external_baseline.py" export $ARGS --out_dir "$DIR"
  set +u                                     # the module scripts use unset variables
  if ! type module >/dev/null 2>&1; then     # submitted from a shell without the module command (as in meta.sbatch)
    source /opt/ohpc/admin/lmod/lmod/init/bash
    export MODULEPATH=/opt/ohpc/pub/modulefiles:/opt/easybuild/modules/all
  fi
  ( [ "$METHOD" != segpfn ] || module load GCCcore/14.3.0 CUDA/13.1.0; source "$BASE/external/$VENV/bin/activate"; set -u
    python "$CODE/scripts/drivers/run_official.py" --method "$METHOD" $ARGS_M --episodes "$DIR/episodes.json" --pred_dir "$DIR/pred_$NAME" )
  set -u
  "$BASE/.venv/bin/python" "$CODE/scripts/external_baseline.py" score $ARGS --pred_dir "$DIR/pred_$NAME" \
    --out results_external_confirm --external_method "$NAME" --name "${D}_${SPLIT}_${SHOTS}shot_s${SEED}_${NAME}_official"
)
FAILED=0
for S in "${SETS[@]}"; do
  one_set "$S" & wait $! || { echo "Error: $S failed" >&2; FAILED=1; }
done
exit $FAILED
