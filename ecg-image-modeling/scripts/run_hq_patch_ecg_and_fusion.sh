#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"

HQ_MANIFEST="modeling/outputs/manifests/ecg_image_manifest_hq_balanced20k.csv"
FEATURE_TAG="pulse_patch_hq_balanced20k"
FEATURE_DIR="modeling/outputs/features/${FEATURE_TAG}"
PATCH_TAG="pulse_patch_cnn2_c256_lr1e4_pos20_hq20k"
PATCH_PRED="modeling/outputs/predictions/ecg_patch_head_${PATCH_TAG}_predictions.csv"

echo "[$(date '+%F %T')] [hq-chain] build HQ modeling manifest"
python3 modeling/scripts/build_hq_balanced20k_manifest.py \
  --source-manifest external_data/ecg_images_hq_balanced20k/manifest.csv \
  --split-manifest modeling/outputs/manifests/clinical_ecg_matched_manifest.csv \
  --out "$HQ_MANIFEST"

if [[ -f "${FEATURE_DIR}/summary.json" && -f "${FEATURE_DIR}/cls.npy" && -f "${FEATURE_DIR}/patches.npy" && -f "${FEATURE_DIR}/metadata.csv" ]]; then
  echo "[$(date '+%F %T')] [hq-chain] reuse existing patch embeddings: ${FEATURE_DIR}"
else
  echo "[$(date '+%F %T')] [hq-chain] extract PULSE full patch embeddings"
  python3 modeling/scripts/extract_pulse_patch_embeddings.py \
    --config modeling/configs/lowq_residual_fusion.yaml \
    --manifest-path "$HQ_MANIFEST" \
    --feature-tag "$FEATURE_TAG" \
    --batch-size 64 \
    --num-workers 4 \
    --dtype float16
fi

echo "[$(date '+%F %T')] [hq-chain] train pure ECG patch head on HQ images"
python3 modeling/scripts/train_ecg_patch_head.py \
  --config modeling/configs/lowq_residual_fusion.yaml \
  --feature-dir "$FEATURE_DIR" \
  --feature-tag "$PATCH_TAG" \
  --head-type cnn \
  --batch-size 128 \
  --epochs 50 \
  --patience 10 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --cnn-channels 256 \
  --conv-layers 2 \
  --mlp-hidden 256 \
  --dropout 0.10 \
  --train-pos-frac 0.20 \
  --num-workers 2 \
  --resume

echo "[$(date '+%F %T')] [hq-chain] validation-selected score fusion: clinical + HQ patch"
python3 modeling/scripts/evaluate_multiscore_fusion.py \
  --out-tag score_fusion_clinical_hq_patch_best_only \
  --label-source hq_patch \
  --source hq_patch="$PATCH_PRED" \
  --alpha-step 0.02

echo "[$(date '+%F %T')] [hq-chain] trained gated score fusion head: clinical + HQ patch"
python3 modeling/scripts/train_score_fusion_head.py \
  --out-tag score_head_gated_clin_hq_patch_s010 \
  --mode gated \
  --feature-mode all \
  --label-source hq_patch \
  --source hq_patch="$PATCH_PRED" \
  --epochs 80 \
  --patience 12 \
  --batch-size 512 \
  --hidden 64 \
  --dropout 0.20 \
  --learning-rate 3e-4 \
  --weight-decay 1e-4 \
  --residual-scale 0.10 \
  --gate-l1 0.005

echo "[$(date '+%F %T')] [hq-chain] trained logistic score fusion head: clinical + HQ patch"
python3 modeling/scripts/train_score_fusion_head.py \
  --out-tag score_head_logistic_clin_hq_patch_all \
  --mode logistic \
  --feature-mode all \
  --label-source hq_patch \
  --source hq_patch="$PATCH_PRED"

echo "[$(date '+%F %T')] [hq-chain] done"
