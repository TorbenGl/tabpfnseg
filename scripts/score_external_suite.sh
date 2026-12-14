#!/usr/bin/env bash
# Score all official-baseline predictions of a dataset/split with our metric (login node, our .venv).
#   bash scripts/score_external_suite.sh <dataset> <split> <episodes> <limit> <out_root> <shots...>
#   bash scripts/score_external_suite.sh isic test 600 300 results_xdomain 1 5
set -uo pipefail
cd "$(dirname "$0")/.."
DS=$1; SPLIT=$2; EPS=$3; LIMIT=$4; ROOT=$5; shift 5
PURPOSE=report; [ "$SPLIT" = "val" ] && PURPOSE=tune
for K in "$@"; do
  for M in segpfn_full segpfn_crf-only insid3 insid3crf frost; do
    D=external/${DS}_${SPLIT}_${K}shot/pred_$M
    N=$(ls "$D" 2>/dev/null | wc -l)
    if [ "$N" -lt "$LIMIT" ]; then echo "$DS ${K}shot $M: only $N/$LIMIT masks, skipped"; continue; fi
    NAME=$M; [ "$M" = insid3crf ] && NAME=insid3_crf
    .venv/bin/python scripts/external_baseline.py score --dataset "$DS" --split "$SPLIT" --purpose $PURPOSE \
      --episodes "$EPS" --limit "$LIMIT" --shots "$K" --seed 0 --out "$ROOT" --pred_dir "$D" \
      --external_method "$NAME" --name "${DS}_${SPLIT}_${K}shot_s0_${NAME}_official" 2>&1 | tail -1
  done
done
