#!/usr/bin/env bash
set -euo pipefail

ROOT="__FACT_ROOT__"
cd "$ROOT"

AF_TAG="code15_patch_cnn2_c256_afdiag_from5epmortality_lowq_5ep"
AF_DIR="modeling/outputs/code15/${AF_TAG}"
BASE_DIR="modeling/outputs/code15/code15_patch_cnn2_c256_lr1e4_pos20_lowq_5ep_5y_mortality"
FT_TAG="${AF_TAG}_ukb_ft_af_5y_death"

echo "[afdiag-chain] start $(date)"
echo "[afdiag-chain] stage1 CODE AF diagnosis strengthening -> ${AF_TAG}"
conda run --no-capture-output -n ecdd python modeling/scripts/train_code15_image_patch_prognosis.py \
  --manifest external_data/code15_images_lowq_5y_mortality/manifest.csv \
  --label-col AF \
  --eligible-col "" \
  --tag "$AF_TAG" \
  --init-checkpoint-dir "$BASE_DIR" \
  --device auto \
  --head-type cnn \
  --cnn-channels 256 \
  --conv-layers 2 \
  --mlp-hidden 256 \
  --dropout 0.15 \
  --batch-size 64 \
  --epochs 5 \
  --patience 5 \
  --learning-rate 5e-5 \
  --weight-decay 1e-4 \
  --train-pos-frac 0.30 \
  --selection-metric auprc \
  --num-workers 4 \
  --seed 42

echo "[afdiag-chain] stage1 eval val/test"
conda run --no-capture-output -n ecdd python modeling/scripts/train_code15_image_patch_prognosis.py \
  --manifest external_data/code15_images_lowq_5y_mortality/manifest.csv \
  --label-col AF \
  --eligible-col "" \
  --tag "$AF_TAG" \
  --device auto \
  --head-type cnn \
  --cnn-channels 256 \
  --conv-layers 2 \
  --mlp-hidden 256 \
  --dropout 0.15 \
  --batch-size 64 \
  --train-pos-frac 0.30 \
  --selection-metric auprc \
  --num-workers 4 \
  --eval-only \
  --eval-splits val test

echo "[afdiag-chain] stage2 UKB AF prognosis fine-tune -> ${FT_TAG}"
conda run --no-capture-output -n ecdd python modeling/scripts/finetune_code15_patch_on_ukb_prognosis.py \
  --checkpoint-dir "$AF_DIR" \
  --task AF \
  --tag "$FT_TAG" \
  --device auto \
  --epochs 25 \
  --patience 6 \
  --learning-rate 3e-5 \
  --train-pos-frac 0.30 \
  --batch-size 512 \
  --num-workers 2 \
  --selection-metric auprc

echo "[afdiag-chain] complete $(date)"
echo "[afdiag-chain] CODE metrics ${AF_DIR}/metrics_eval_val_test.json"
echo "[afdiag-chain] UKB metrics modeling/outputs/code15_ukb_finetune/${FT_TAG}/metrics.json"
