#!/usr/bin/env bash
set -euo pipefail

ROOT="__FACT_ROOT__"
cd "$ROOT"

FIVE_TAG="code15_patch_cnn2_c256_lr1e4_pos20_lowq_5ep_5y_mortality"
TEN_TAG="code15_patch_cnn2_c256_lr1e4_pos20_lowq_5y_mortality"
FIVE_DIR="modeling/outputs/code15/${FIVE_TAG}"
TEN_DIR="modeling/outputs/code15/${TEN_TAG}"
FIVE_METRICS="${FIVE_DIR}/ukb_external_5y_death_metrics.json"
TEN_METRICS="${TEN_DIR}/ukb_external_5y_death_metrics.json"
RUN_ROOT="modeling/outputs/code15_ukb_finetune/auto_after_code5ep"
mkdir -p "$RUN_ROOT" modeling/outputs/logs

echo "[auto] start $(date)"
echo "[auto] first sleep 3600s before checking 5-epoch chain"
sleep 3600

while [[ ! -s "$FIVE_METRICS" ]]; do
  echo "[auto] waiting for ${FIVE_METRICS} at $(date)"
  sleep 900
done

if [[ ! -s "$TEN_METRICS" ]]; then
  echo "[auto] 10-epoch external metrics missing; running it now"
  python3 modeling/scripts/evaluate_code15_patch_on_ukb_prognosis.py \
    --checkpoint-dir "$TEN_DIR" \
    --device auto \
    --batch-size 512 \
    --num-workers 2
fi

SELECT_ENV="${RUN_ROOT}/selected_code_base.env"
python3 - "$FIVE_DIR" "$TEN_DIR" "$FIVE_METRICS" "$TEN_METRICS" > "$SELECT_ENV" <<'PY'
import json
import math
import sys
from pathlib import Path

five_dir, ten_dir, five_metrics, ten_metrics = map(Path, sys.argv[1:])

def mean_metric(path, key):
    data = json.loads(path.read_text())
    vals = [float(data[t][key]) for t in ["AF", "IHD"] if t in data and data[t].get(key) is not None]
    vals = [v for v in vals if math.isfinite(v)]
    return sum(vals) / len(vals) if vals else float("-inf")

five_auprc = mean_metric(five_metrics, "auprc")
ten_auprc = mean_metric(ten_metrics, "auprc")
five_auroc = mean_metric(five_metrics, "auroc")
ten_auroc = mean_metric(ten_metrics, "auroc")
if five_auprc >= ten_auprc:
    tag = five_dir.name
    path = five_dir
    reason = "mean_auprc"
else:
    tag = ten_dir.name
    path = ten_dir
    reason = "mean_auprc"
print(f"SELECTED_CODE_TAG={tag!r}")
print(f"SELECTED_CODE_DIR={str(path)!r}")
print(f"SELECT_REASON={reason!r}")
print(f"FIVE_MEAN_AUPRC={five_auprc!r}")
print(f"TEN_MEAN_AUPRC={ten_auprc!r}")
print(f"FIVE_MEAN_AUROC={five_auroc!r}")
print(f"TEN_MEAN_AUROC={ten_auroc!r}")
PY

# shellcheck disable=SC1090
source "$SELECT_ENV"
echo "[auto] selected CODE base: ${SELECTED_CODE_TAG} reason=${SELECT_REASON}"
echo "[auto] 5ep mean AUPRC=${FIVE_MEAN_AUPRC} AUROC=${FIVE_MEAN_AUROC}"
echo "[auto] 10ep mean AUPRC=${TEN_MEAN_AUPRC} AUROC=${TEN_MEAN_AUROC}"

for TASK in AF IHD; do
  OUT_TAG="${SELECTED_CODE_TAG}_ukb_ft_${TASK,,}_5y_death"
  echo "[auto] fine-tuning ${TASK} -> ${OUT_TAG} at $(date)"
  python3 modeling/scripts/finetune_code15_patch_on_ukb_prognosis.py \
    --checkpoint-dir "$SELECTED_CODE_DIR" \
    --task "$TASK" \
    --tag "$OUT_TAG" \
    --device auto \
    --epochs 25 \
    --patience 6 \
    --learning-rate 3e-5 \
    --train-pos-frac 0.30 \
    --batch-size 512 \
    --num-workers 2 \
    --selection-metric auprc
done

CLIN_ENV="${RUN_ROOT}/selected_clinical_preds.tsv"
python3 > "$CLIN_ENV" <<'PY'
import json
from pathlib import Path

candidates = {
    "AF": [
        ("base", Path("modeling/outputs/metrics/clinical_prognosis_af_5y_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_af_5y_predictions.csv")),
        ("attn_pool", Path("modeling/outputs/metrics/clinical_prognosis_af_5y_attn_pool_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_af_5y_attn_pool_predictions.csv")),
        ("token_mean", Path("modeling/outputs/metrics/clinical_prognosis_af_5y_token_mean_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_af_5y_token_mean_predictions.csv")),
        ("token_transformer", Path("modeling/outputs/metrics/clinical_prognosis_af_5y_token_transformer_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_af_5y_token_transformer_predictions.csv")),
    ],
    "IHD": [
        ("base", Path("modeling/outputs/metrics/clinical_prognosis_ihd_5y_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_ihd_5y_predictions.csv")),
        ("attn_pool", Path("modeling/outputs/metrics/clinical_prognosis_ihd_5y_attn_pool_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_ihd_5y_attn_pool_predictions.csv")),
        ("token_mean", Path("modeling/outputs/metrics/clinical_prognosis_ihd_5y_token_mean_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_ihd_5y_token_mean_predictions.csv")),
        ("token_transformer", Path("modeling/outputs/metrics/clinical_prognosis_ihd_5y_token_transformer_metrics.json"), Path("modeling/outputs/predictions/clinical_prognosis_ihd_5y_token_transformer_predictions.csv")),
    ],
}

for task, rows in candidates.items():
    best = None
    for name, metric_path, pred_path in rows:
        if not metric_path.exists() or not pred_path.exists():
            continue
        data = json.loads(metric_path.read_text())
        score = float(data["val"]["death_auprc"])
        if best is None or score > best[0]:
            best = (score, name, pred_path)
    if best is None:
        raise SystemExit(f"No clinical prediction candidate for {task}")
    print(f"{task}\t{best[1]}\t{best[0]}\t{best[2]}")
PY

while IFS=$'\t' read -r TASK CLIN_NAME CLIN_VAL_AUPRC CLIN_PRED; do
  ECG_TAG="${SELECTED_CODE_TAG}_ukb_ft_${TASK,,}_5y_death"
  ECG_PRED="modeling/outputs/code15_ukb_finetune/${ECG_TAG}/predictions.csv"
  OUT_TAG="prognosis_score_fusion_${TASK,,}_5y_death_${CLIN_NAME}_${SELECTED_CODE_TAG}_ukbft"
  echo "[auto] fusion ${TASK}: clinical=${CLIN_NAME} val_death_auprc=${CLIN_VAL_AUPRC}, ecg=${ECG_TAG}"
  python3 modeling/scripts/evaluate_prognosis_score_fusion.py \
    --task "$TASK" \
    --clinical-pred "$CLIN_PRED" \
    --ecg-pred "$ECG_PRED" \
    --out-tag "$OUT_TAG" \
    --select-metric auprc
done < "$CLIN_ENV"

python3 - "$SELECT_ENV" "$CLIN_ENV" > "${RUN_ROOT}/summary.json" <<'PY'
import json
import sys
from pathlib import Path

select_env, clin_env = map(Path, sys.argv[1:])
selected = {}
for line in select_env.read_text().splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        selected[k] = v.strip("'")
clinical = []
for line in clin_env.read_text().splitlines():
    task, name, val_auprc, pred = line.split("\t")
    clinical.append({"task": task, "clinical_model": name, "val_death_auprc": float(val_auprc), "prediction": pred})
out = {"selected_code": selected, "selected_clinical": clinical}
print(json.dumps(out, indent=2))
PY

echo "[auto] complete $(date)"
echo "[auto] summary ${RUN_ROOT}/summary.json"
