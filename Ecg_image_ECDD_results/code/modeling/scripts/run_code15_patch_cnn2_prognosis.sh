#!/usr/bin/env bash
set -euo pipefail

conda run --no-capture-output -n ecdd python -u modeling/scripts/train_code15_image_patch_prognosis.py \
  --manifest external_data/code15_images_lowq_5y_mortality/manifest.csv \
  --label-col death_5y \
  --eligible-col death_5y_eligible \
  --tag code15_patch_cnn2_c256_lr1e4_pos20_lowq_5y_mortality \
  --device cuda \
  --head-type cnn \
  --cnn-channels 256 \
  --conv-layers 2 \
  --mlp-hidden 256 \
  --dropout 0.15 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --train-pos-frac 0.20 \
  --batch-size 64 \
  --epochs 20 \
  --patience 5 \
  --num-workers 4 \
  --amp
