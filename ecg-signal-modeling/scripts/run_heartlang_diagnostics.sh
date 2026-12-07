#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

UKB_QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks"
CODE15_QRS_DIR="ecg-signal-modeling/outputs/features/heartlang_qrs_code15_100k"
BASE_CLS_FEATURES="ecg-signal-modeling/outputs/features/heartlang_base_ukb_signal_tasks_cls.npz"
ADAPT_CLS_FEATURES="ecg-signal-modeling/outputs/features/heartlang_contpretrain_code15_100k_ukb_trainonly_features_cls.npz"
ADAPT_CKPT="ecg-signal-modeling/outputs/models/heartlang_contpretrain_code15_100k_ukb_trainonly/best.pt"

conda run -n ecdd python ecg-signal-modeling/scripts/analyze_heartlang_vq_coverage.py \
  --qrs-dir "${UKB_QRS_DIR}" \
  --name ukb \
  --qrs-dir "${CODE15_QRS_DIR}" \
  --name code15_100k \
  --out ecg-signal-modeling/outputs/audits/heartlang_vq_coverage_ukb_code15_100k.json \
  --device cuda \
  --batch-size 256

if [[ ! -f "${BASE_CLS_FEATURES}" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_features.py \
    --qrs-dir "${UKB_QRS_DIR}" \
    --checkpoint HeartLang/checkpoints/heartlang_base/checkpoint-200.pth \
    --out "${BASE_CLS_FEATURES}" \
    --pool cls \
    --device cuda \
    --batch-size 256
fi

if [[ ! -f "${ADAPT_CLS_FEATURES}" ]]; then
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_heartlang_features.py \
    --qrs-dir "${UKB_QRS_DIR}" \
    --checkpoint "${ADAPT_CKPT}" \
    --out "${ADAPT_CLS_FEATURES}" \
    --pool cls \
    --device cuda \
    --batch-size 256
fi

for spec in \
  "${BASE_CLS_FEATURES}:heartlang_base_cls" \
  "${ADAPT_CLS_FEATURES}:heartlang_contpretrain_code15_100k_ukb_trainonly_cls"
do
  features="${spec%%:*}"
  tag="${spec##*:}"
  conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
    --features "${features}" \
    --task primary4 \
    --out-tag "${tag}_primary4_mlp" \
    --epochs 50 \
    --patience 8 \
    --batch-size 512 \
    --device cuda

  conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
    --features "${features}" \
    --task af_hf \
    --out-tag "${tag}_af_hf_mlp" \
    --epochs 60 \
    --patience 10 \
    --batch-size 256 \
    --pos-frac 0.50 \
    --select-metric auprc \
    --device cuda

  conda run -n ecdd python ecg-signal-modeling/scripts/train_heartlang_signal_heads.py \
    --features "${features}" \
    --task ihd_death \
    --out-tag "${tag}_ihd_death_mlp" \
    --epochs 60 \
    --patience 10 \
    --batch-size 256 \
    --pos-frac 0.50 \
    --select-metric auprc \
    --device cuda
done
