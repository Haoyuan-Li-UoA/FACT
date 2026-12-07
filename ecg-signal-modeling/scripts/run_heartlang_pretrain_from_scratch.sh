#!/usr/bin/env bash
# From-scratch HeartLang pretraining on community ECG data (UKB + CODE-15 full).
# Uses MIMIC-IV VQ-HBR codebook (frozen), trains HeartLang backbone from random init.
set -euo pipefail

cd "$(dirname "$0")/../.."

UKB_QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks"
CODE15_QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_code15_full"
OUT_DIR="ecg-signal-modeling/outputs/models/heartlang_scratch_community"
FEATURES_NPZ="ecg-signal-modeling/outputs/features/heartlang_scratch_community_ukb_features.npz"
FEATURES_CLS_NPZ="ecg-signal-modeling/outputs/features/heartlang_scratch_community_ukb_features_cls.npz"

# ── Step 1: UKB QRS cache (already built, skip if present) ──────────────────
if [[ ! -f "${UKB_QRS_DIR}/qrs_data.npy" ]]; then
  echo "[1/4] Building UKB QRS cache..."
  __FACT_HOME__/miniconda3/envs/ecdd/bin/python ecg-signal-modeling/scripts/extract_heartlang_qrs_tokens.py \
    --out-dir "${UKB_QRS_DIR}"
else
  echo "[1/4] UKB QRS cache already exists, skipping."
fi

# ── Step 2: CODE-15 full QRS cache (305k records, no --limit) ───────────────
if [[ ! -f "${CODE15_QRS_DIR}/qrs_data.npy" ]]; then
  echo "[2/4] Building CODE-15 full QRS cache (~305k records)..."
  __FACT_HOME__/miniconda3/envs/ecdd/bin/python ecg-signal-modeling/scripts/extract_heartlang_qrs_tokens.py \
    --manifest ecg-signal-modeling/outputs/signal_data/code15/manifest.csv \
    --signal-root ecg-signal-modeling/outputs/signal_data \
    --out-dir "${CODE15_QRS_DIR}" \
    --source-fs 400 \
    --id-col record_id
else
  echo "[2/4] CODE-15 full QRS cache already exists, skipping."
fi

# ── Step 3: From-scratch pretraining ────────────────────────────────────────
# Hyperparameters for from-scratch (not fine-tuning):
#   lr=5e-4, warmup=5 epochs, total=50 epochs, mask_ratio=0.75, batch=64
echo "[3/4] From-scratch pretraining (50 epochs)..."
__FACT_HOME__/miniconda3/envs/ecdd/bin/python ecg-signal-modeling/scripts/continue_heartlang_pretraining.py \
  --qrs-dir "${UKB_QRS_DIR}" \
  --unsplit-train-qrs-dir "${CODE15_QRS_DIR}" \
  --init-checkpoint "" \
  --output-dir "${OUT_DIR}" \
  --batch-size 64 \
  --epochs 50 \
  --warmup-epochs 5 \
  --lr 5e-4 \
  --min-lr 1e-5 \
  --weight-decay 0.05 \
  --mask-ratio 0.75 \
  --clip-grad 3.0 \
  --device cuda \
  --num-workers 4 \
  --eval-every 5 \
  --save-every 10 \
  --seed 42

# ── Step 4: Extract UKB features with new backbone ──────────────────────────
echo "[4/4] Extracting UKB features..."
__FACT_HOME__/miniconda3/envs/ecdd/bin/python ecg-signal-modeling/scripts/extract_heartlang_features.py \
  --qrs-dir "${UKB_QRS_DIR}" \
  --checkpoint "${OUT_DIR}/best.pt" \
  --out "${FEATURES_NPZ}" \
  --device cuda \
  --batch-size 256

__FACT_HOME__/miniconda3/envs/ecdd/bin/python ecg-signal-modeling/scripts/extract_heartlang_features.py \
  --qrs-dir "${UKB_QRS_DIR}" \
  --checkpoint "${OUT_DIR}/best.pt" \
  --out "${FEATURES_CLS_NPZ}" \
  --pool cls \
  --device cuda \
  --batch-size 256

echo "Done. Features saved to:"
echo "  ${FEATURES_NPZ}"
echo "  ${FEATURES_CLS_NPZ}"
