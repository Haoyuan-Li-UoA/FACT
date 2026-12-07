#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ecg_patch_embedding_cnn.log"
FEATURE_TAG="pulse_patch_lowq"
FEATURE_DIR="modeling/outputs/features/${FEATURE_TAG}"
HEAD_TAG="pulse_patch_cnn6_lowq"

{
  echo "[patch-chain] started: $(date)"
  echo "[patch-chain] feature_dir=${FEATURE_DIR}"

  if [[ ! -f "${FEATURE_DIR}/summary.json" ]]; then
    echo "[patch-chain] step 1/2: extracting PULSE CLS + patch embeddings"
    conda run --no-capture-output -n ecdd python -u modeling/scripts/extract_pulse_patch_embeddings.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-tag "${FEATURE_TAG}" \
      --batch-size 64 \
      --dtype float16
  else
    echo "[patch-chain] step 1/2: reuse existing ${FEATURE_DIR}/summary.json"
  fi

  echo "[patch-chain] step 2/2: training 6-layer CNN + MLP patch head"
  conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
    --config modeling/configs/lowq_residual_fusion.yaml \
    --feature-dir "${FEATURE_DIR}" \
    --feature-tag "${HEAD_TAG}" \
    --batch-size 128 \
    --epochs 40 \
    --patience 8 \
    --cnn-channels 256 \
    --conv-layers 6 \
    --mlp-hidden 256 \
    --dropout 0.15 \
    --resume

  echo "[patch-chain] finished: $(date)"
} 2>&1 | tee -a "$LOG_FILE"
