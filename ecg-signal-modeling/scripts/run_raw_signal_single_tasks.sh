#!/usr/bin/env bash
set -euo pipefail

COMMON=(
  --arch raw_cnn
  --target-len 500
  --channels 32
  --hidden 128
  --epochs 20
  --patience 5
  --batch-size 512
  --cache-shards 2
  --signal-cache ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz
  --signal-noise 0.01
  --time-mask 0.05
)

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task af_prevalent \
  --out-tag rawsignal_af_prevalent_raw_cnn_single \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_prevalent \
  --out-tag rawsignal_ihd_prevalent_raw_cnn_single \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task af_5y \
  --out-tag rawsignal_af_5y_raw_cnn_single \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_5y \
  --out-tag rawsignal_ihd_5y_raw_cnn_single \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task af_hf \
  --out-tag rawsignal_af_hf_raw_cnn_single \
  "${COMMON[@]}"

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_death \
  --out-tag rawsignal_ihd_death_raw_cnn_single_from_scratch \
  "${COMMON[@]}"
