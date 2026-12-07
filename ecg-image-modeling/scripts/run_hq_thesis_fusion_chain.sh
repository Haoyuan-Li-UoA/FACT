#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="__FACT_ROOT__"
cd "$ROOT"

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"

HQ_IMAGE_DIR="external_data/ecg_images_hq_balanced20k"
CLIP_CKPT="modeling/outputs/models/clip_pretrain_clip_ecg_proj_hq_balanced20k/clip_best.pt"

echo "[chain] high-quality Thesis-style fusion chain started: $(date)"
echo "[chain] root: $ROOT"
echo "[chain] high-quality ECG dir: $HQ_IMAGE_DIR"

echo "[chain] step 1/4: generate high-quality balanced 20k ECG subset"
conda run --no-capture-output -n ecdd python -u pipeline/step3b_ecg_hq_balanced_subset.py \
  --workers 4 \
  --out-dir "$HQ_IMAGE_DIR" \
  --target-images 20000 \
  --dpi 160 \
  --output-format jpg \
  --jpeg-quality 92

echo "[chain] step 2/4: build manifests with train eid-level balancing"
conda run --no-capture-output -n ecdd python -u modeling/scripts/build_manifests.py \
  --config modeling/configs/default.yaml

echo "[chain] step 3/4: CLIP ECG-clinical pretraining on high-quality images"
conda run --no-capture-output -n ecdd python -u modeling/scripts/train_clip_pretrain.py \
  --config modeling/configs/default.yaml \
  --resume

echo "[chain] waiting for CLIP checkpoint: $CLIP_CKPT"
for i in $(seq 1 60); do
  if [[ -s "$CLIP_CKPT" ]]; then
    echo "[chain] found CLIP checkpoint after ${i} checks"
    break
  fi
  sleep 5
done
if [[ ! -s "$CLIP_CKPT" ]]; then
  echo "[chain][error] CLIP checkpoint missing after wait: $CLIP_CKPT" >&2
  exit 1
fi
sleep 10

echo "[chain] step 4/4: train latest fusion on balanced high-quality data"
conda run --no-capture-output -n ecdd python -u modeling/scripts/train_fusion.py \
  --config modeling/configs/default.yaml \
  --resume

echo "[chain] high-quality Thesis-style fusion chain finished: $(date)"
