#!/usr/bin/env bash
# Export one dataset/split/shot episode set and submit ALL official baselines on it (login node).
#   bash slurm/external_suite.sh <dataset> <split> <episodes> <limit> <shots...>
#   bash slurm/external_suite.sh isic test 600 300 1 5
# Baselines (official code, own environments): SegPFN full + crf-only, INSID3 without + with its CRF, FROST.
# Episodes are identical to our runs with the same --dataset/--split/--episodes/--limit/--shots/--seed 0.
set -euo pipefail
cd "$(dirname "$0")/.."
DS=$1; SPLIT=$2; EPS=$3; LIMIT=$4; shift 4
PURPOSE=report; [ "$SPLIT" = "val" ] && PURPOSE=tune
MODS="GCCcore/14.3.0 CUDA/13.1.0"
mkdir -p logs
for K in "$@"; do
  OUT=external/${DS}_${SPLIT}_${K}shot
  if [ ! -f "$OUT/episodes.json" ]; then
    .venv/bin/python scripts/external_baseline.py export --dataset "$DS" --split "$SPLIT" --purpose $PURPOSE \
      --episodes "$EPS" --limit "$LIMIT" --shots "$K" --seed 0 --out_dir "$OUT"
  fi
  E="--episodes $OUT/episodes.json"
  for MODE in full crf-only; do
    MODULES="$MODS" sbatch slurm/external.sbatch external/.venv-segpfn python scripts/drivers/run_official.py \
      --method segpfn --repo external/SegPFN --segpfn_mode $MODE $E --pred_dir $OUT/pred_segpfn_$MODE
  done
  sbatch slurm/external.sbatch external/.venv-insid3 python scripts/drivers/run_official.py \
    --method insid3 --repo external/INSID3 --crf 0 $E --pred_dir $OUT/pred_insid3
  MODULES="$MODS" sbatch slurm/external.sbatch external/.venv-insid3 python scripts/drivers/run_official.py \
    --method insid3 --repo external/INSID3 --crf 1 $E --pred_dir $OUT/pred_insid3crf
  sbatch slurm/external.sbatch external/.venv-frost python scripts/drivers/run_official.py \
    --method frost --repo external/FROST --ckpt external/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
    $E --pred_dir $OUT/pred_frost
done
