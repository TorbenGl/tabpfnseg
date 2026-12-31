#!/usr/bin/env bash
#SBATCH --job-name=tabpfn-meta-speed
#SBATCH --partition=gpu-node-bw
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
# Time and GPU memory per new image, one method after the other on the same GPU, the same episodes, 1 and 5 examples.
# Everything counts: reading the images, features, network, steps after it, writing or scoring the mask (not: loading the models).
#   CODE=~/tabpfnseg_meta_code/<sha> sbatch --export=ALL slurm/speed.sbatch        (from ~/tabpfnseg_meta)
set -euo pipefail
BASE=${BASE:-$HOME/tabpfnseg} N=${N:-50} D=${D:-aqb_suim} M=${M:-results_meta/coco_Q/best.pt}
ARMS=${ARMS:-"$M lp:qm:v5:$M do:results_meta/coco_F/best.pt lp:qm:v5:do:results_meta/coco_F/best.pt"}
CRF_PATH=${CRF_PATH:-$PWD/crf_rtx}                                    # SegPFN's CRF built for the RTX card (empty: the one of its environment)
OUT=$PWD/speed_${SLURM_JOB_ID:-local}
export TABPFNSEG_DATA=${TABPFNSEG_DATA:-$BASE/datasets} OMP_NUM_THREADS=12 PYTHONUNBUFFERED=1 PYTHONPATH=$CODE
export TABPFN_NO_BROWSER=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TABPFN_MODEL_CACHE_DIR=${TABPFN_MODEL_CACHE_DIR:-$BASE/checkpoints/tabpfn} HF_HOME=${HF_HOME:-$BASE/checkpoints/hf}
nvidia-smi --query-gpu=name --format=csv,noheader || true
if ! type module >/dev/null 2>&1; then
  set +u; source /opt/ohpc/admin/lmod/lmod/init/bash; export MODULEPATH=/opt/ohpc/pub/modulefiles:/opt/easybuild/modules/all; set -u
fi
for K in 1 5; do
  for A in $ARMS; do                                     # one arm per call, so that no features are shared
    echo "== ours $A, $K examples"
    ( cd "$PWD"; "$BASE/.venv/bin/python" -P -m tabpfnseg.meta.evaluate --dataset "$D" --episodes 300 --limit "$N" --shots "$K" \
        --out "$OUT/ours" --arms "$A" | grep "s/ep\|DONE" )
  done
  E=$OUT/${D}_${K}shot
  "$BASE/.venv/bin/python" "$CODE/scripts/external_baseline.py" export --dataset "$D" --split val --purpose tune --episodes 300 \
    --limit "$N" --shots "$K" --seed 0 --episode_dir episodes --out_dir "$E"
  for X in segpfn adaptive; do
    echo "== $X, $K examples"
    if [ $X = segpfn ]; then V=.venv-segpfn ARGS="--repo $BASE/external/SegPFN --segpfn_mode full"
    else V=.venv-frost ARGS="--repo $BASE/external/adaptive-cut --ckpt $BASE/external/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"; fi
    ( set +u; [ $X != segpfn ] || module load GCCcore/14.3.0 CUDA/13.1.0; source "$BASE/external/$V/bin/activate"; unset PYTHONPATH; [ $X != segpfn ] || export PYTHONPATH="$CRF_PATH"
      python "$CODE/scripts/drivers/run_official.py" --method $X $ARGS --episodes "$E/episodes.json" --pred_dir "$E/pred_$X" | grep "s/ep" )
  done
done
