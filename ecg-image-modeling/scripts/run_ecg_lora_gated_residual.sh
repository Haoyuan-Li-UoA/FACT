#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ecg_lora_gated_residual.log"

{
  echo "[gated-lora] started: $(date)"
  echo "[gated-lora] ECG LoRA gated clinical-base residual"
  conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_lora.py \
    --config modeling/configs/lowq_residual_fusion.yaml \
    --mode gated_residual \
    --feature-tag pulse_lora_gated_residual_lowq_r8 \
    --batch-size 8 \
    --residual-scale 0.10 \
    --delta-l2-weight 0.01 \
    --gate-l1-weight 0.01 \
    --gate-init-bias -4.0 \
    --resume
  echo "[gated-lora] finished: $(date)"
} 2>&1 | tee -a "$LOG_FILE"
