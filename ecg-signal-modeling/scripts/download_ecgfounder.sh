#!/usr/bin/env bash
set -euo pipefail

hf download PKUDigitalHealth/ECGFounder \
  --include '12_lead_ECGFounder.pth' '1_lead_ECGFounder.pth' 'config.json' 'README.md' \
  --local-dir ecg-signal-modeling/checkpoints/ecgfounder
