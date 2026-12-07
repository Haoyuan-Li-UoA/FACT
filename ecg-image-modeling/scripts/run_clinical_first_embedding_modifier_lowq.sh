#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p modeling/outputs/logs

python3 -u modeling/scripts/train_clinical_first_embedding_modifier.py \
  --out-tag clinical_first_embedding_modifier_lowq \
  --epochs 45 \
  --patience 8 \
  --batch-size 256 \
  --lr 1e-4 \
  --dropout 0.15 \
  --train-pos-frac 0.25 \
  --gate-bias -3 \
  --gate-l1 0.005 \
  --delta-l2 0.01 \
  --delta-bound 4 \
  --brier-weight 0.05 \
  --num-workers 0 \
  2>&1 | tee modeling/outputs/logs/clinical_first_embedding_modifier_lowq.log
