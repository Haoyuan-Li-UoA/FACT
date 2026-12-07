#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

echo "[$(date '+%F %T')] [fullpatch-crossattn] start"
python3 -m py_compile modeling/scripts/train_full_patch_clinical_crossattn.py

python3 modeling/scripts/train_full_patch_clinical_crossattn.py \
  --out-tag fullpatch_clinical_crossattn_lowq_finetune \
  --batch-size 96 \
  --epochs 35 \
  --patience 8 \
  --lr 1e-4 \
  --dropout 0.15 \
  --train-pos-frac 0.20

python3 modeling/scripts/train_full_patch_clinical_crossattn.py \
  --out-tag fullpatch_clinical_crossattn_lowq_freezeclin \
  --batch-size 96 \
  --epochs 35 \
  --patience 8 \
  --lr 1e-4 \
  --dropout 0.15 \
  --train-pos-frac 0.20 \
  --freeze-clinical

echo "[$(date '+%F %T')] [fullpatch-crossattn] done"
