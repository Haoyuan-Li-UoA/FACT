#!/usr/bin/env bash
set -euo pipefail
cd __FACT_ROOT__
PY=__FACT_HOME__/miniconda3/envs/ecdd/bin/python
ROOT=__FACT_ROOT__

CODE_CKPT="$ROOT/modeling/outputs/code15/code15_patch_cnn2_c256_lr1e4_pos20_lowq_5ep_5y_mortality"
FEATURE_DIR="$ROOT/modeling/outputs/features/ihd_prognosis_cohort"

for SEED in 1 2 3 4 5; do
  echo "=== G1 seed=${SEED} (UKB-only, no CODE pretraining) ==="
  $PY ecg-image-modeling/scripts/train_ecg_prognosis_patch_head.py \
    --config ecg-image-modeling/configs/lowq_residual_fusion.yaml \
    --feature-dir "$FEATURE_DIR" --feature-tag ihd_prognosis_cohort \
    --label-csv "$ROOT/ukb_all/ecg_af_ihd_prognosis_labels.csv" \
    --tasks ihd --endpoints death --horizon 5 \
    --head-type cnn --cnn-channels 256 --conv-layers 2 --mlp-hidden 256 --dropout 0.3 \
    --learning-rate 2e-5 --weight-decay 0.005 --train-pos-frac 0.25 \
    --epochs 20 --patience 5 --batch-size 512 \
    --seed "$SEED" \
    --out-tag "g1_ihd_death_5y_seed${SEED}" \
    --device cuda 2>&1 | grep -vE "it/s\]|UserWarning|torch.as_tensor|FutureWarning|weights_only|warnings.warn"

  echo "=== G3 seed=${SEED} (CODE-15% pretrain -> UKB fine-tune) ==="
  $PY ecg-image-modeling/scripts/finetune_code15_patch_on_ukb_prognosis.py \
    --checkpoint-dir "$CODE_CKPT" \
    --task IHD --tag "g3_ihd_death_5y_seed${SEED}" \
    --feature-dir "$FEATURE_DIR" \
    --labels "$ROOT/ukb_all/ecg_af_ihd_prognosis_labels.csv" \
    --out-root "$ROOT/modeling/outputs/code15_ukb_finetune" \
    --horizon 5 \
    --head-type cnn --cnn-channels 256 --conv-layers 2 --mlp-hidden 256 --dropout 0.3 \
    --learning-rate 2e-5 --weight-decay 0.005 --train-pos-frac 0.25 \
    --epochs 20 --patience 5 --batch-size 512 \
    --seed "$SEED" --selection-metric auroc \
    --device cuda 2>&1 | grep -vE "it/s\]|UserWarning|torch.as_tensor|FutureWarning|weights_only|warnings.warn"
done
echo "ALL DONE"
