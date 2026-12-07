#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

echo "[$(date '+%F %T')] [doctor-logistic-final] start four independent tasks"
python3 -m py_compile modeling/scripts/train_clinical_logistic_pairwise_fusion.py

python3 modeling/scripts/train_clinical_logistic_pairwise_fusion.py \
  --out-tag doctor_logistic_four_tasks_clinical_ecg_logit_none_trainval \
  --class-weight none \
  --pairwise-transform logit \
  --train-split train_val

python3 - <<'PY'
import json
from pathlib import Path
import pandas as pd

metric_path = Path("modeling/outputs/metrics/doctor_logistic_four_tasks_clinical_ecg_logit_none_trainval_metrics.json")
metrics = json.loads(metric_path.read_text())
test = metrics["test"]
rows = []
for disease, task in [("AF", "prevalent"), ("AF", "incident"), ("IHD", "prevalent"), ("IHD", "incident")]:
    key = f"{disease}_{task}"
    rows.append({
        "task": key,
        "n_eids": test[f"{key}_pairwise_logistic_n_eids"],
        "positive_rate": test[f"{key}_pairwise_logistic_positive_rate"],
        "clinical_logistic_auroc": test[f"{key}_clinical_logistic_auroc"],
        "ecg_auroc": test[f"{key}_ecg_auroc"],
        "pairwise_logistic_auroc": test[f"{key}_pairwise_logistic_auroc"],
        "clinical_logistic_auprc": test[f"{key}_clinical_logistic_auprc"],
        "ecg_auprc": test[f"{key}_ecg_auprc"],
        "pairwise_logistic_auprc": test[f"{key}_pairwise_logistic_auprc"],
    })
out = Path("modeling/outputs/metrics/doctor_logistic_four_tasks_summary_test.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print(f"[doctor-logistic-final] wrote {out}")
print(pd.DataFrame(rows).to_string(index=False))
PY

echo "[$(date '+%F %T')] [doctor-logistic-final] done"
