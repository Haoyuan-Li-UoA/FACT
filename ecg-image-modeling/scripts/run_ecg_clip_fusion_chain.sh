#!/usr/bin/env bash
set -euo pipefail

cd __FACT_ROOT__
mkdir -p modeling/outputs/logs

echo "[$(date '+%F %T')] stage 1/3: ECG-only v2 onset training started"
conda run --no-capture-output -n ecdd python -u modeling/scripts/train_ecg_baseline.py \
  --config modeling/configs/default.yaml --resume
echo "[$(date '+%F %T')] stage 1/3: ECG-only v2 onset training finished"

echo "[$(date '+%F %T')] stage 2/3: ECG-clinical CLIP pretraining started"
conda run --no-capture-output -n ecdd python -u modeling/scripts/train_clip_pretrain.py \
  --config modeling/configs/default.yaml --resume
echo "[$(date '+%F %T')] stage 2/3: ECG-clinical CLIP pretraining finished"

CLIP_CKPT="modeling/outputs/models/clip_pretrain_clip_ecg_proj/clip_best.pt"
echo "[$(date '+%F %T')] waiting for CLIP checkpoint: ${CLIP_CKPT}"
for i in $(seq 1 60); do
  if [[ -s "${CLIP_CKPT}" ]]; then
    echo "[$(date '+%F %T')] found CLIP checkpoint: ${CLIP_CKPT}"
    break
  fi
  if [[ "${i}" -eq 60 ]]; then
    echo "[$(date '+%F %T')] ERROR: CLIP checkpoint not found after waiting: ${CLIP_CKPT}" >&2
    exit 1
  fi
  sleep 5
done
sleep 10

echo "[$(date '+%F %T')] stage 3/3: fusion downstream training started"
conda run --no-capture-output -n ecdd python -u modeling/scripts/train_fusion.py \
  --config modeling/configs/default.yaml --resume
echo "[$(date '+%F %T')] stage 3/3: fusion downstream training finished"

echo "[$(date '+%F %T')] all stages finished"
