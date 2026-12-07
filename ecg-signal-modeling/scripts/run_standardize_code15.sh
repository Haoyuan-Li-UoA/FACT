#!/usr/bin/env bash
set -euo pipefail

conda run -n ecdd python ecg-signal-modeling/data_processing/standardize_ecg_signals.py \
  --dataset code15 \
  --code15-root external_data/code15_raw/extracted \
  --out-dir ecg-signal-modeling/outputs/signal_data \
  --shard-size 2048 \
  --overwrite
