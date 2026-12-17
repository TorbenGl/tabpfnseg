#!/usr/bin/env bash
# Many-shot baselines: export one dataset/split/shot episode set (if missing) and submit SegPFN (official, cap 1,024)
# and SegPFN without the context cap (external/SegPFN_ctxall, scripts/make_segpfn_variant.sh all), mode full.
#   bash slurm/shots_suite.sh <dataset> <split> <episodes> <limit> <shots...>
#   sbatch slurm/export_suite.sbatch ...  with SUITE=shots_suite.sh to run the export on a compute node
set -euo pipefail
cd "$(dirname "$0")/.."
DS=$1; SPLIT=$2; EPS=$3; LIMIT=$4; shift 4
PURPOSE=report; [ "$SPLIT" = "val" ] && PURPOSE=tune
MODS="GCCcore/14.3.0 CUDA/13.1.0"
mkdir -p logs
# the uncapped copy must exist before (login node: bash scripts/make_segpfn_variant.sh all), never built by
# several parallel jobs at once
[ -d external/SegPFN_ctxall ] || { echo "external/SegPFN_ctxall missing: run bash scripts/make_segpfn_variant.sh all"; exit 1; }
for K in "$@"; do
  OUT=external/${DS}_${SPLIT}_${K}shot
  if [ ! -f "$OUT/episodes.json" ]; then
    .venv/bin/python scripts/external_baseline.py export --dataset "$DS" --split "$SPLIT" --purpose $PURPOSE \
      --episodes "$EPS" --limit "$LIMIT" --shots "$K" --seed 0 --out_dir "$OUT"
  fi
  E="--episodes $OUT/episodes.json"
  for V in SegPFN SegPFN_ctxall; do
    TAG=segpfn_full; [ "$V" = SegPFN_ctxall ] && TAG=segpfn-ctxall_full
    MODULES="$MODS" sbatch --time=${TIME:-12:00:00} --mem=64G slurm/external.sbatch \
      external/.venv-segpfn python scripts/drivers/run_official.py \
      --method segpfn --repo external/$V --segpfn_mode full $E --pred_dir $OUT/pred_$TAG
  done
done
