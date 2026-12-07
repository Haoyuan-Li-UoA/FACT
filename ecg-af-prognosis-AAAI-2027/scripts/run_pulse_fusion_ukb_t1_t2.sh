#!/usr/bin/env bash
set -euo pipefail
cd __FACT_ROOT__
PY=__FACT_HOME__/miniconda3/envs/ecdd/bin/python

echo "=== UKB T1 clinical+fusion (n=400) ==="
$PY ecg-af-prognosis-AAAI-2027/scripts/run_pulse_clinical_fusion_ukb.py \
  --task T1_prevalent --print-every 40

echo "=== UKB T2 clinical+fusion (n=200) ==="
$PY ecg-af-prognosis-AAAI-2027/scripts/run_pulse_clinical_fusion_ukb.py \
  --task T2_incident_strict --print-every 40

echo "ALL DONE"
