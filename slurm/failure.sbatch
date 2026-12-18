#!/usr/bin/env bash
#SBATCH --job-name=tabpfnseg-failure
#SBATCH --partition=compute-node
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
# Failure analysis (scripts/failure_analysis.py) of the plain TabPFN recipe, CPU only, from saved scores.
# Pairs: TabPFN vs kNN (same table) and TabPFN vs SegPFN full (official, same episodes), 1-shot (+ ISIC 5-shot).
#   sbatch slurm/failure.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
R=_dinov3_l_layers24_patch_all_ctx0_native_minmax_px1024
T=${R}_v3.5_est8
run() {  # <results dir> <dataset_split_Kshot>
  local d=$1 p=$2
  python scripts/failure_analysis.py --run $d/${p}_s0_tabpfn$T --ref $d/${p}_s0_knn$R --out results_failure/vs_knn || true
  python scripts/failure_analysis.py --run $d/${p}_s0_tabpfn$T --ref $d/${p}_s0_segpfn_full_official \
    --out results_failure/vs_segpfn || true
}
for p in isic_test_1shot deepglobe_test_1shot chestx_test_1shot isic_test_5shot; do run results_xdomain $p; done
for c in trashcan uiis10k suim seaclear; do run results_aquabench aqb_${c}_val_1shot; done
