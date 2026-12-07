#!/usr/bin/env bash
set -euo pipefail

PRETRAIN_TAG=rawsignal_code15_mortality5y_raw_cnn_pretrain
PRETRAIN_CKPT=ecg-signal-modeling/outputs/models/${PRETRAIN_TAG}/best.pt

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task code15_mortality_5y \
  --arch raw_cnn \
  --out-tag "${PRETRAIN_TAG}" \
  --target-len 500 \
  --channels 32 \
  --hidden 128 \
  --epochs 12 \
  --patience 4 \
  --batch-size 512 \
  --cache-shards 2 \
  --preload \
  --signal-noise 0.01 \
  --time-mask 0.05

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_death \
  --arch raw_cnn \
  --out-tag rawsignal_ihd_death_raw_cnn_code15init_headonly \
  --target-len 500 \
  --channels 32 \
  --hidden 128 \
  --epochs 30 \
  --patience 8 \
  --batch-size 256 \
  --cache-shards 2 \
  --preload \
  --init-checkpoint "${PRETRAIN_CKPT}" \
  --freeze-backbone

python3 ecg-signal-modeling/scripts/train_raw_signal_heads.py \
  --task ihd_death \
  --arch raw_cnn \
  --out-tag rawsignal_ihd_death_raw_cnn_code15init_finetune \
  --target-len 500 \
  --channels 32 \
  --hidden 128 \
  --epochs 30 \
  --patience 8 \
  --batch-size 256 \
  --cache-shards 2 \
  --preload \
  --lr 0.0002 \
  --init-checkpoint "${PRETRAIN_CKPT}"
