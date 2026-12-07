#!/usr/bin/env bash
set -euo pipefail

CACHE="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz"
PRETRAIN_TAG="rawsignal_code15_mortality5y_raw_inception_pretrain"
PRETRAIN_CKPT="ecg-signal-modeling/outputs/models/${PRETRAIN_TAG}/best.pt"

COMMON=(
  --arch raw_inception
  --target-len 500
  --channels 48
  --hidden 192
  --epochs 18
  --patience 5
  --batch-size 384
  --signal-noise 0.015
  --time-mask 0.08
  --lead-dropout 0.05
  --dropout 0.35
  --weight-decay 0.0003
)

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task code15_mortality_5y \
  --out-tag "${PRETRAIN_TAG}" \
  --preload \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_death \
  --out-tag rawsignal_ihd_death_raw_inception_code15init_headonly_focal \
  --signal-cache "${CACHE}" \
  --init-checkpoint "${PRETRAIN_CKPT}" \
  --freeze-backbone \
  --loss focal \
  --focal-gamma 2.0 \
  --pos-frac 0.50 \
  --pos-weight-cap 50 \
  --select-metric auprc \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_death \
  --out-tag rawsignal_ihd_death_raw_inception_code15init_finetune_focal \
  --signal-cache "${CACHE}" \
  --init-checkpoint "${PRETRAIN_CKPT}" \
  --lr 0.0002 \
  --loss focal \
  --focal-gamma 2.0 \
  --pos-frac 0.50 \
  --pos-weight-cap 50 \
  --select-metric auprc \
  "${COMMON[@]}"

