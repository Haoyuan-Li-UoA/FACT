#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/clinical_first_modifier_sweep.log"

run_one() {
  local tag="$1"
  shift
  echo "[clinical-first-sweep] START ${tag}: $(date)"
  python3 -u modeling/scripts/train_clinical_first_modifier.py \
    --out-tag "${tag}" \
    --epochs 120 \
    --patience 18 \
    "$@"
  echo "[clinical-first-sweep] DONE ${tag}: $(date)"
}

{
  echo "[clinical-first-sweep] started: $(date)"

  run_one clinical_first_modifier_clin_patch_score_gb4_d2_r005 \
    --hidden 48 --dropout 0.20 --learning-rate 2e-4 \
    --gate-bias -4.0 --delta-bound 2.0 --gate-l1 0.010 --delta-l2 0.020 \
    --rank-weight 0.05 --brier-weight 0.10

  run_one clinical_first_modifier_clin_patch_score_gb3_d3_r010 \
    --hidden 48 --dropout 0.20 --learning-rate 2e-4 \
    --gate-bias -3.0 --delta-bound 3.0 --gate-l1 0.005 --delta-l2 0.010 \
    --rank-weight 0.10 --brier-weight 0.15

  run_one clinical_first_modifier_clin_patch_score_gb2_d3_r010 \
    --hidden 48 --dropout 0.20 --learning-rate 2e-4 \
    --gate-bias -2.0 --delta-bound 3.0 --gate-l1 0.003 --delta-l2 0.010 \
    --rank-weight 0.10 --brier-weight 0.10

  run_one clinical_first_modifier_clin_patch_score_gb3_d5_r020 \
    --hidden 64 --dropout 0.25 --learning-rate 1.5e-4 \
    --gate-bias -3.0 --delta-bound 5.0 --gate-l1 0.005 --delta-l2 0.015 \
    --rank-weight 0.20 --brier-weight 0.05

  run_one clinical_first_modifier_clin_patch_score_gb4_d4_r000 \
    --hidden 32 --dropout 0.30 --learning-rate 1e-4 \
    --gate-bias -4.0 --delta-bound 4.0 --gate-l1 0.010 --delta-l2 0.020 \
    --rank-weight 0.00 --brier-weight 0.20

  echo "[clinical-first-sweep] finished: $(date)"
} 2>&1 | tee -a "$LOG_FILE"
