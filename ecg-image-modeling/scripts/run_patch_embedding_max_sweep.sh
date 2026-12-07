#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/../.."

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/patch_embedding_max_sweep.log"
FEATURE_TAG="pulse_patch_lowq"
FEATURE_DIR="modeling/outputs/features/${FEATURE_TAG}"
METRIC_DIR="modeling/outputs/metrics"
SELECTION_JSON="${METRIC_DIR}/best_patch_embedding_max_selection.json"

run_step() {
  local name="$1"
  shift
  echo "[patch-max] START ${name}: $(date)"
  "$@"
  local status=$?
  if [[ $status -eq 0 ]]; then
    echo "[patch-max] DONE ${name}: $(date)"
  else
    echo "[patch-max] FAILED ${name} status=${status}: $(date)"
  fi
  return $status
}

{
  echo "[patch-max] started: $(date)"

  if [[ ! -f "${FEATURE_DIR}/summary.json" ]]; then
    run_step "extract-pulse-patch-embeddings" \
      conda run --no-capture-output -n ecdd python -u modeling/scripts/extract_pulse_patch_embeddings.py \
        --config modeling/configs/lowq_residual_fusion.yaml \
        --feature-tag "${FEATURE_TAG}" \
        --batch-size 64 \
        --dtype float16
    if [[ $? -ne 0 ]]; then
      echo "[patch-max] embedding extraction failed; cannot continue."
      exit 1
    fi
  else
    echo "[patch-max] reuse existing ${FEATURE_DIR}/summary.json"
  fi

  declare -a TAGS=(
    "pulse_patch_cnn2_c128_lr1e4_lowq"
    "pulse_patch_cnn2_c256_lr1e4_pos20_lowq"
    "pulse_patch_cnn2_c256_nocls_lowq"
    "pulse_patch_mscnn3_c192_lowq"
    "pulse_patch_mscnn5_c256_lowq"
    "pulse_patch_attention_q8_c256_lowq"
    "pulse_patch_transformer2_c192_lowq"
  )

  run_step "cnn2-c128-lr1e-4" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_cnn2_c128_lr1e4_lowq \
      --head-type cnn \
      --batch-size 192 --epochs 50 --patience 10 \
      --cnn-channels 128 --conv-layers 2 --mlp-hidden 256 \
      --dropout 0.10 --learning-rate 1e-4 --weight-decay 1e-4 \
      --train-pos-frac 0.30 --resume

  run_step "cnn2-c256-lr1e-4-pos20" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_cnn2_c256_lr1e4_pos20_lowq \
      --head-type cnn \
      --batch-size 128 --epochs 50 --patience 10 \
      --cnn-channels 256 --conv-layers 2 --mlp-hidden 256 \
      --dropout 0.10 --learning-rate 1e-4 --weight-decay 1e-4 \
      --train-pos-frac 0.20 --resume

  run_step "cnn2-c256-no-cls" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_cnn2_c256_nocls_lowq \
      --head-type cnn \
      --batch-size 128 --epochs 50 --patience 10 \
      --cnn-channels 256 --conv-layers 2 --mlp-hidden 256 \
      --dropout 0.15 --learning-rate 1e-4 --weight-decay 1e-4 \
      --train-pos-frac 0.30 --no-cls --resume

  run_step "multiscale-cnn3-c192" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_mscnn3_c192_lowq \
      --head-type multiscale \
      --batch-size 128 --epochs 50 --patience 10 \
      --cnn-channels 192 --conv-layers 3 --mlp-hidden 384 \
      --dropout 0.15 --learning-rate 1e-4 --weight-decay 1e-4 \
      --train-pos-frac 0.30 --resume

  run_step "multiscale-cnn5-c256" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_mscnn5_c256_lowq \
      --head-type multiscale \
      --batch-size 96 --epochs 50 --patience 10 \
      --cnn-channels 256 --conv-layers 5 --mlp-hidden 384 \
      --dropout 0.20 --learning-rate 8e-5 --weight-decay 2e-4 \
      --train-pos-frac 0.30 --resume

  run_step "attention-q8-c256" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_attention_q8_c256_lowq \
      --head-type attention \
      --batch-size 128 --epochs 50 --patience 10 \
      --cnn-channels 256 --mlp-hidden 384 --n-queries 8 \
      --dropout 0.15 --learning-rate 1e-4 --weight-decay 1e-4 \
      --train-pos-frac 0.30 --resume

  run_step "transformer2-c192-fixed-pos" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_patch_head.py \
      --config modeling/configs/lowq_residual_fusion.yaml \
      --feature-dir "${FEATURE_DIR}" \
      --feature-tag pulse_patch_transformer2_c192_lowq \
      --head-type transformer \
      --batch-size 96 --epochs 50 --patience 10 \
      --cnn-channels 192 --mlp-hidden 384 \
      --transformer-layers 2 --transformer-heads 4 \
      --dropout 0.15 --learning-rate 8e-5 --weight-decay 2e-4 \
      --train-pos-frac 0.30 --resume

  echo "[patch-max] selecting best patch embedding head by validation mean AUROC"
  conda run --no-capture-output -n ecdd python -u modeling/scripts/select_best_patch_head.py \
    --metric-dir "${METRIC_DIR}" \
    --tags "${TAGS[@]}" \
    --out "${SELECTION_JSON}"
  if [[ $? -ne 0 ]]; then
    echo "[patch-max] no completed metrics."
    exit 1
  fi

  echo "[patch-max] best selection:"
  cat "${SELECTION_JSON}"
  echo
  echo "[patch-max] finished: $(date)"
} 2>&1 | tee -a "$LOG_FILE"
