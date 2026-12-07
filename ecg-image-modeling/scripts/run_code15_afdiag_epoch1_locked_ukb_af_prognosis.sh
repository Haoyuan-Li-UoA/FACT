#!/usr/bin/env bash
set -euo pipefail

ROOT="__FACT_ROOT__"
cd "$ROOT"

CKPT_DIR="modeling/outputs/code15/code15_patch_cnn2_c256_afdiag_from5epmortality_lowq_epoch1_locked"
FT_TAG="code15_patch_cnn2_c256_afdiag_from5epmortality_lowq_epoch1_locked_ukb_ft_af_5y_death"

echo "[afdiag-epoch1-ukb] start $(date)"
echo "[afdiag-epoch1-ukb] checkpoint ${CKPT_DIR}"
echo "[afdiag-epoch1-ukb] UKB AF prognosis fine-tune -> ${FT_TAG}"

conda run --no-capture-output -n ecdd python modeling/scripts/finetune_code15_patch_on_ukb_prognosis.py \
  --checkpoint-dir "$CKPT_DIR" \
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

echo "[afdiag-epoch1-ukb] complete $(date)"
echo "[afdiag-epoch1-ukb] UKB metrics modeling/outputs/code15_ukb_finetune/${FT_TAG}/metrics.json"
