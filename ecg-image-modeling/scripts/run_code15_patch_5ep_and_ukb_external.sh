#!/usr/bin/env bash
set -euo pipefail

TAG="code15_patch_cnn2_c256_lr1e4_pos20_lowq_5ep_5y_mortality"
CKPT_DIR="modeling/outputs/code15/${TAG}"

conda run --no-capture-output -n ecdd python -u modeling/scripts/train_code15_image_patch_prognosis.py \
  --manifest external_data/code15_images_lowq_5y_mortality/manifest.csv \
  --label-col death_5y \
  --eligible-col death_5y_eligible \
  --tag "${TAG}" \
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
  --epochs 5 \
  --patience 10 \
  --num-workers 4 \
  --amp

conda run --no-capture-output -n ecdd python -u modeling/scripts/train_code15_image_patch_prognosis.py \
  --tag "${TAG}" \
  --device cuda \
  --batch-size 64 \
  --num-workers 4 \
  --eval-only \
  --eval-splits val test

conda run --no-capture-output -n ecdd python -u modeling/scripts/evaluate_code15_patch_on_ukb_prognosis.py \
  --checkpoint-dir "${CKPT_DIR}" \
  --device cuda \
  --batch-size 512 \
  --num-workers 2 \
  --tasks AF IHD \
  --horizon 5
