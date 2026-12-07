#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

echo "[$(date '+%F %T')] [doctor-logistic-incident2] start"
python3 -m py_compile modeling/scripts/train_clinical_logistic_pairwise_fusion.py

for weight in none balanced; do
  for transform in logit prob both; do
    echo "[$(date '+%F %T')] [doctor-logistic-incident2] class_weight=${weight} transform=${transform}"
    python3 modeling/scripts/train_clinical_logistic_pairwise_fusion.py \
      --out-tag "doctor_logistic_incident2_clinical_ecg_patch_${transform}_${weight}_trainval" \
      --class-weight "${weight}" \
      --pairwise-transform "${transform}" \
      --train-split train_val \
      --task-mode incident
  done
done

echo "[$(date '+%F %T')] [doctor-logistic-incident2] done"
