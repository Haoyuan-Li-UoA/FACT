#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

UKB_QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks"
CODE15_QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_code15_100k"
OUT_DIR="ecg-signal-modeling/outputs/models/heartlang_contpretrain_code15_100k_ukb_trainonly"
ADAPTED_FEATURES="ecg-signal-modeling/outputs/features/heartlang_contpretrain_code15_100k_ukb_trainonly_features.npz"

if [[ ! -f "${UKB_QRS_DIR}/qrs_data.npy" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_qrs_tokens.py \
    --out-dir "${UKB_QRS_DIR}"
fi

if [[ ! -f "${CODE15_QRS_DIR}/qrs_data.npy" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_qrs_tokens.py \
    --manifest ecg-signal-modeling/outputs/signal_data/code15/manifest.csv \
    --signal-root ecg-signal-modeling/outputs/signal_data \
    --out-dir "${CODE15_QRS_DIR}" \
    --source-fs 400 \
    --id-col record_id \
    --limit 100000
fi

conda run -n ecdd python ecg-signal-modeling/scripts/continue_heartlang_pretraining.py \
  --qrs-dir "${UKB_QRS_DIR}" \
  --unsplit-train-qrs-dir "${CODE15_QRS_DIR}" \
  --output-dir "${OUT_DIR}" \
  --batch-size 32 \
  --epochs 3 \
  --lr 1e-5 \
  --min-lr 2e-6 \
  --weight-decay 0.05 \
  --mask-ratio 0.50 \
  --device cuda \
  --num-workers 0 \
  --save-every 0

conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_features.py \
  --qrs-dir "${UKB_QRS_DIR}" \
  --checkpoint "${OUT_DIR}/best.pt" \
  --out "${ADAPTED_FEATURES}" \
  --device cuda \
  --batch-size 256

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
  --features "${ADAPTED_FEATURES}" \
  --task primary4 \
  --out-tag heartlang_contpretrain_code15_100k_ukb_trainonly_primary4_mlp \
  --epochs 50 \
  --patience 8 \
  --batch-size 512 \
  --device cuda

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
  --features "${ADAPTED_FEATURES}" \
  --task af_hf \
  --out-tag heartlang_contpretrain_code15_100k_ukb_trainonly_af_hf_mlp \
  --epochs 60 \
  --patience 10 \
  --batch-size 256 \
  --pos-frac 0.50 \
  --select-metric auprc \
  --device cuda

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
  --features "${ADAPTED_FEATURES}" \
  --task ihd_death \
  --out-tag heartlang_contpretrain_code15_100k_ukb_trainonly_ihd_death_mlp \
  --epochs 60 \
  --patience 10 \
  --batch-size 256 \
  --pos-frac 0.50 \
  --select-metric auprc \
  --device cuda
