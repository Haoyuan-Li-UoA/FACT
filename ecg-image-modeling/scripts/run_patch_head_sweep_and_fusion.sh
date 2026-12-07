#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/../.."

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/patch_head_sweep_and_fusion.log"
FEATURE_TAG="pulse_patch_lowq"
FEATURE_DIR="modeling/outputs/features/${FEATURE_TAG}"
METRIC_DIR="modeling/outputs/metrics"
SELECTION_JSON="${METRIC_DIR}/best_patch_head_selection.json"

run_step() {
  local name="$1"
  shift
  echo "[patch-sweep] START ${name}: $(date)"
  "$@"
  local status=$?
  if [[ $status -eq 0 ]]; then
    echo "[patch-sweep] DONE ${name}: $(date)"
  else
    echo "[patch-sweep] FAILED ${name} status=${status}: $(date)"
  fi
  return $status
}

{
  echo "[patch-sweep] started: $(date)"

  if [[ ! -f "${FEATURE_DIR}/summary.json" ]]; then
    run_step "extract-pulse-patch-embeddings" \
      conda run --no-capture-output -n ecdd python -u modeling/scripts/extract_pulse_patch_embeddings.py \
        --config modeling/configs/lowq_residual_fusion.yaml \
        --feature-tag "${FEATURE_TAG}" \
        --batch-size 64 \
        --dtype float16
    if [[ $? -ne 0 ]]; then
      echo "[patch-sweep] embedding extraction failed; cannot continue."
      exit 1
    fi
  else
    echo "[patch-sweep] reuse existing ${FEATURE_DIR}/summary.json"
  fi

  declare -a TAGS=(
    "pulse_patch_attention_lowq"
    "pulse_patch_cnn2_lowq"
    "pulse_patch_cnn4_lowq"
    "pulse_patch_transformer_lowq"
    "pulse_patch_lead_lowq"
  )

  run_step "B-attention-pooling" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_attention_lowq \
      --head-type attention \
      --batch-size 128 --epochs 40 --patience 8 --cnn-channels 256 --mlp-hidden 256 --dropout 0.15 --resume

  run_step "C-cnn2-attention-pooling" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_cnn2_lowq \
      --head-type cnn \
      --batch-size 128 --epochs 40 --patience 8 --cnn-channels 256 --conv-layers 2 --mlp-hidden 256 --dropout 0.15 --resume

  run_step "C-cnn4-attention-pooling" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_cnn4_lowq \
      --head-type cnn \
      --batch-size 128 --epochs 40 --patience 8 --cnn-channels 256 --conv-layers 4 --mlp-hidden 256 --dropout 0.15 --resume

  run_step "D-tiny-transformer-pooling" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_transformer_lowq \
      --head-type transformer \
      --batch-size 128 --epochs 40 --patience 8 --cnn-channels 256 --mlp-hidden 256 --dropout 0.15 --resume

  run_step "E-lead-aware-pooling" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_lead_lowq \
      --head-type lead \
      --batch-size 128 --epochs 40 --patience 8 --cnn-channels 256 --mlp-hidden 256 --dropout 0.15 --resume

  echo "[patch-sweep] selecting best patch head by validation mean AUROC"
  conda run --no-capture-output -n ecdd python -u modeling/scripts/select_best_patch_head.py \
    --metric-dir "${METRIC_DIR}" \
    --tags "${TAGS[@]}" \
    --out "${SELECTION_JSON}"
  if [[ $? -ne 0 ]]; then
    echo "[patch-sweep] no completed patch head metrics; skip fusion."
    exit 1
  fi

  BEST_TAG="$(conda run --no-capture-output -n ecdd python - <<'PY'
import json
print(json.load(open("modeling/outputs/metrics/best_patch_head_selection.json"))["best"]["tag"])
PY
)"
  echo "[patch-sweep] best patch head: ${BEST_TAG}"

  echo "[patch-sweep] training thesis-style cross-attention fusion using existing best fusion path"
  # This uses the existing thesis-style ECG-patch(Q) × clinical-token(K,V)
  # fusion pipeline. The selected patch head is recorded above as the ECG-only
  # winner; the fusion module still uses PULSE patch tokens directly, matching
  # the thesis cross-attention strategy and avoiding an extra fragile adapter.
  run_step "cross-attention-fusion" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_fusion.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --resume

  echo "[patch-sweep] finished: $(date)"
} 2>&1 | tee -a "$LOG_FILE"
