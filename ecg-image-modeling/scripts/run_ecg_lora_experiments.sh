#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="__FACT_ROOT__"
cd "$ROOT"

mkdir -p modeling/outputs/logs

echo "[lora-chain] started: $(date)"
echo "[lora-chain] step 1/2: ECG LoRA direct classification"
conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_lora.py \
  --config modeling/configs/lowq_residual_fusion.yaml \
  --mode classification \
  --feature-tag pulse_lora_classification_lowq_r8 \
  --batch-size 8 \
  --resume

echo "[lora-chain] step 2/2: ECG LoRA clinical residual"
conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_lora.py \
  --config modeling/configs/lowq_residual_fusion.yaml \
  --mode residual \
  --feature-tag pulse_lora_residual_lowq_r8 \
  --batch-size 8 \
  --residual-scale 0.10 \
  --delta-l2-weight 0.01 \
  --resume

echo "[lora-chain] finished: $(date)"
