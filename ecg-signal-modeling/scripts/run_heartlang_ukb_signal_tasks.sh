#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks"
FEATURES="ecg-signal-modeling/outputs/features/heartlang_base_ukb_signal_tasks.npz"

if [[ ! -f "${QRS_DIR}/qrs_data.npy" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_qrs_tokens.py \
    --out-dir "${QRS_DIR}"
fi

if [[ ! -f "${FEATURES}" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_features.py \
    --qrs-dir "${QRS_DIR}" \
    --out "${FEATURES}" \
    --device auto \
    --batch-size 256
fi

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
  --features "${FEATURES}" \
  --task primary4 \
  --out-tag heartlang_base_primary4_mlp \
  --epochs 50 \
  --patience 8 \
  --batch-size 512 \
  --device auto

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
  --features "${FEATURES}" \
  --task af_hf \
  --out-tag heartlang_base_af_hf_mlp \
  --epochs 60 \
  --patience 10 \
  --batch-size 256 \
  --pos-frac 0.50 \
  --select-metric auprc \
  --device auto

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
  --features "${FEATURES}" \
  --task ihd_death \
  --out-tag heartlang_base_ihd_death_mlp \
  --epochs 60 \
  --patience 10 \
  --batch-size 256 \
  --pos-frac 0.50 \
  --select-metric auprc \
  --device auto
