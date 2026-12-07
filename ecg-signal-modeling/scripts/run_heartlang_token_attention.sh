#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks"
BASE_CKPT="HeartLang/checkpoints/heartlang_base/checkpoint-200.pth"
ADAPT_CKPT="ecg-signal-modeling/outputs/models/heartlang_contpretrain_code15_100k_ukb_trainonly/best.pt"

if [[ ! -f "${QRS_DIR}/qrs_data.npy" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_qrs_tokens.py \
    --out-dir "${QRS_DIR}"
fi

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_token_attention_heads.py \
  --qrs-dir "${QRS_DIR}" \
  --checkpoint "${BASE_CKPT}" \
  --task primary4 \
  --out-tag heartlang_base_primary4_tokenattn \
  --epochs 35 \
  --patience 6 \
  --batch-size 64 \
  --device auto

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_token_attention_heads.py \
  --qrs-dir "${QRS_DIR}" \
  --checkpoint "${BASE_CKPT}" \
  --task af_hf \
  --out-tag heartlang_base_af_hf_tokenattn \
  --epochs 45 \
  --patience 8 \
  --batch-size 32 \
  --pos-frac 0.50 \
  --select-metric auprc \
  --device auto

conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_token_attention_heads.py \
  --qrs-dir "${QRS_DIR}" \
  --checkpoint "${BASE_CKPT}" \
  --task ihd_death \
  --out-tag heartlang_base_ihd_death_tokenattn \
  --epochs 45 \
  --patience 8 \
  --batch-size 32 \
  --pos-frac 0.50 \
  --select-metric auprc \
  --device auto

if [[ -f "${ADAPT_CKPT}" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_token_attention_heads.py \
    --qrs-dir "${QRS_DIR}" \
    --checkpoint "${ADAPT_CKPT}" \
    --task primary4 \
    --out-tag heartlang_contpretrain_code15_100k_ukb_trainonly_primary4_tokenattn \
    --epochs 35 \
    --patience 6 \
    --batch-size 64 \
    --device auto

  conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_token_attention_heads.py \
    --qrs-dir "${QRS_DIR}" \
    --checkpoint "${ADAPT_CKPT}" \
    --task af_hf \
    --out-tag heartlang_contpretrain_code15_100k_ukb_trainonly_af_hf_tokenattn \
    --epochs 45 \
    --patience 8 \
    --batch-size 32 \
    --pos-frac 0.50 \
    --select-metric auprc \
    --device auto

  conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_token_attention_heads.py \
    --qrs-dir "${QRS_DIR}" \
    --checkpoint "${ADAPT_CKPT}" \
    --task ihd_death \
    --out-tag heartlang_contpretrain_code15_100k_ukb_trainonly_ihd_death_tokenattn \
    --epochs 45 \
    --patience 8 \
    --batch-size 32 \
    --pos-frac 0.50 \
    --select-metric auprc \
    --device auto
fi
