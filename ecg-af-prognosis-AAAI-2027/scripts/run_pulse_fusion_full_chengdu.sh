#!/usr/bin/env bash
set -euo pipefail
cd __FACT_ROOT__
PY=__FACT_HOME__/miniconda3/envs/ecdd/bin/python

echo "=== T1 full fusion (n=5037) ==="
$PY ecg-af-prognosis-AAAI-2027/scripts/run_pulse_clinical_fusion_chengdu.py \
  --task T1_prevalent \
  --eid-file ecg-af-prognosis-AAAI-2027/experiments/baseline_cache/community_t1_full_eids.csv \
  --out-tag community_t1_full \
  --score-col t1_current_ihd \
  --modalities clinical_ecg \
  --print-every 100

echo "=== T2 full fusion (n=4949) ==="
$PY ecg-af-prognosis-AAAI-2027/scripts/run_pulse_clinical_fusion_chengdu.py \
  --task T2_incident_strict \
  --eid-file ecg-af-prognosis-AAAI-2027/experiments/baseline_cache/community_t2_full_eids.csv \
  --out-tag community_t2_full \
  --score-col t2_new_ihd_5y \
  --modalities clinical_ecg \
  --print-every 100

echo "ALL DONE"
