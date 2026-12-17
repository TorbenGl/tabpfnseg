#!/usr/bin/env bash
# Login node: one export job per AQUABENCH config (val), each then submits SegPFN / INSID3 / FROST for 1 and 5 shots.
#   bash slurm/aquabench_baselines.sh
cd "$(dirname "$0")/.."
declare -A N=([coralscapes]=300 [cou]=300 [deepfish]=56 [l4s]=100 [liaci]=300 [seaclear]=300 [suim]=300 [trashcan]=300 [uiis10k]=300)
for c in "${!N[@]}"; do
  sbatch slurm/export_suite.sbatch "aqb_$c" val "${N[$c]}" "${N[$c]}" 1 5
done
