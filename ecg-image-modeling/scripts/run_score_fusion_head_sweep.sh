#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/../.."

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/score_fusion_head_sweep.log"

PATCH_SRC="patch_best=modeling/outputs/predictions/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv"
LORA_RES_SRC="lora_residual=modeling/outputs/predictions/ecg_lora_multitask_pulse_lora_residual_lowq_r8_predictions.csv"
LORA_GATE_SRC="lora_gated=modeling/outputs/predictions/ecg_lora_multitask_pulse_lora_gated_residual_lowq_r8_predictions.csv"
FUS_RES_SRC="fusion_residual=modeling/outputs/predictions/fusion_multitask_clipproj_clinbase_residual_lowq_predictions.csv"
FUS_V2_SRC="fusion_v2=modeling/outputs/predictions/fusion_multitask_clipproj_clincls_crossattn_v2_predictions.csv"

run_step() {
  local name="$1"
  shift
  echo "[score-fusion-head] START ${name}: $(date)"
  "$@"
  local status=$?
  if [[ $status -eq 0 ]]; then
    echo "[score-fusion-head] DONE ${name}: $(date)"
  else
    echo "[score-fusion-head] FAILED ${name} status=${status}: $(date)"
  fi
  return $status
}

{
  echo "[score-fusion-head] started: $(date)"

  declare -a TAGS=(
    "score_head_logistic_clin_patch_all"
    "score_head_logistic_all_sources_all"
    "score_head_mlp_clin_patch_h32"
    "score_head_mlp_clin_patch_h64"
    "score_head_mlp_all_sources_h32"
    "score_head_mlp_all_sources_h64"
    "score_head_gated_clin_patch_s005"
    "score_head_gated_clin_patch_s010"
    "score_head_gated_all_sources_s005"
    "score_head_gated_all_sources_s010"
  )

  run_step "logistic clinical+patch" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_logistic_clin_patch_all \
      --mode logistic --feature-mode all \
      --source "${PATCH_SRC}"

  run_step "logistic all-sources" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_logistic_all_sources_all \
      --mode logistic --feature-mode all \
      --source "${PATCH_SRC}" --source "${LORA_RES_SRC}" --source "${LORA_GATE_SRC}" --source "${FUS_RES_SRC}" --source "${FUS_V2_SRC}"

  run_step "mlp clinical+patch h32" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_mlp_clin_patch_h32 \
      --mode mlp --feature-mode all --hidden 32 --dropout 0.20 --learning-rate 3e-4 --weight-decay 1e-4 \
      --epochs 100 --patience 14 --source "${PATCH_SRC}"

  run_step "mlp clinical+patch h64" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_mlp_clin_patch_h64 \
      --mode mlp --feature-mode all --hidden 64 --dropout 0.25 --learning-rate 2e-4 --weight-decay 2e-4 \
      --epochs 100 --patience 14 --source "${PATCH_SRC}"

  run_step "mlp all-sources h32" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_mlp_all_sources_h32 \
      --mode mlp --feature-mode all --hidden 32 --dropout 0.25 --learning-rate 2e-4 --weight-decay 2e-4 \
      --epochs 100 --patience 14 \
      --source "${PATCH_SRC}" --source "${LORA_RES_SRC}" --source "${LORA_GATE_SRC}" --source "${FUS_RES_SRC}" --source "${FUS_V2_SRC}"

  run_step "mlp all-sources h64" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_mlp_all_sources_h64 \
      --mode mlp --feature-mode all --hidden 64 --dropout 0.30 --learning-rate 2e-4 --weight-decay 3e-4 \
      --epochs 100 --patience 14 \
      --source "${PATCH_SRC}" --source "${LORA_RES_SRC}" --source "${LORA_GATE_SRC}" --source "${FUS_RES_SRC}" --source "${FUS_V2_SRC}"

  run_step "gated clinical+patch scale005" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_gated_clin_patch_s005 \
      --mode gated --feature-mode all --hidden 32 --dropout 0.20 --learning-rate 3e-4 --weight-decay 1e-4 \
      --residual-scale 0.05 --gate-l1 0.005 --epochs 100 --patience 14 --source "${PATCH_SRC}"

  run_step "gated clinical+patch scale010" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_gated_clin_patch_s010 \
      --mode gated --feature-mode all --hidden 32 --dropout 0.20 --learning-rate 3e-4 --weight-decay 1e-4 \
      --residual-scale 0.10 --gate-l1 0.005 --epochs 100 --patience 14 --source "${PATCH_SRC}"

  run_step "gated all-sources scale005" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_gated_all_sources_s005 \
      --mode gated --feature-mode all --hidden 64 --dropout 0.25 --learning-rate 2e-4 --weight-decay 2e-4 \
      --residual-scale 0.05 --gate-l1 0.005 --epochs 100 --patience 14 \
      --source "${PATCH_SRC}" --source "${LORA_RES_SRC}" --source "${LORA_GATE_SRC}" --source "${FUS_RES_SRC}" --source "${FUS_V2_SRC}"

  run_step "gated all-sources scale010" \
    conda run --no-capture-output -n ecdd python -u modeling/scripts/train_score_fusion_head.py \
      --out-tag score_head_gated_all_sources_s010 \
      --mode gated --feature-mode all --hidden 64 --dropout 0.25 --learning-rate 2e-4 --weight-decay 2e-4 \
      --residual-scale 0.10 --gate-l1 0.005 --epochs 100 --patience 14 \
      --source "${PATCH_SRC}" --source "${LORA_RES_SRC}" --source "${LORA_GATE_SRC}" --source "${FUS_RES_SRC}" --source "${FUS_V2_SRC}"

  echo "[score-fusion-head] selecting best by validation mean AUROC"
  conda run --no-capture-output -n ecdd python -u modeling/scripts/select_best_fusion_head.py \
    --tags "${TAGS[@]}" \
    --out modeling/outputs/metrics/best_score_fusion_head_selection.json

  echo "[score-fusion-head] finished: $(date)"
} 2>&1 | tee -a "$LOG_FILE"
