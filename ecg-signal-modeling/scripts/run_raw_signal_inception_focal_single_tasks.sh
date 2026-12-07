#!/usr/bin/env bash
set -euo pipefail

CACHE="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz"

COMMON=(
  --arch raw_inception
  --target-len 500
  --channels 48
  --hidden 192
  --epochs 24
  --patience 6
  --batch-size 384
  --cache-shards 2
  --signal-cache "${CACHE}"
  --signal-noise 0.015
  --time-mask 0.08
  --lead-dropout 0.05
  --dropout 0.35
  --weight-decay 0.0003
)

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task af_prevalent \
  --out-tag rawsignal_af_prevalent_raw_inception_aug_single \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_prevalent \
  --out-tag rawsignal_ihd_prevalent_raw_inception_aug_single \
  "${COMMON[@]}"

RARE_COMMON=(
  "${COMMON[@]}"
  --loss focal
  --focal-gamma 2.0
  --pos-frac 0.50
  --pos-weight-cap 50
  --select-metric auprc
)

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task af_5y \
  --out-tag rawsignal_af_5y_raw_inception_focal_single \
  "${RARE_COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_5y \
  --out-tag rawsignal_ihd_5y_raw_inception_focal_single \
  "${RARE_COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task af_hf \
  --out-tag rawsignal_af_hf_raw_inception_focal_single \
  "${RARE_COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_death \
  --out-tag rawsignal_ihd_death_raw_inception_focal_single \
  "${RARE_COMMON[@]}"

