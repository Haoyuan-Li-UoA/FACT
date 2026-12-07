#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

LOG_DIR="modeling/outputs/logs"
mkdir -p "$LOG_DIR"

CHAIN_LOG="$LOG_DIR/clinical_af_hf_stroke_repr_sweep.log"

run_one() {
  local repr="$1"
  local tag="clinical_prognosis_af_5y_hf_stroke_${repr}"
  local log_file="$LOG_DIR/${tag}.log"

  {
    echo "[$(date '+%F %T')] START ${tag}"
    python3 -u modeling/scripts/train_clinical_prognosis.py \
      --tasks af \
      --endpoints hf stroke \
      --out-tag "$tag" \
      --representation "$repr" \
      --freeze-encoder \
      --epochs 50 \
      --patience 8 \
      --batch-size 512 \
      --device auto
    echo "[$(date '+%F %T')] DONE ${tag}"
  } 2>&1 | tee "$log_file"
}

{
  echo "[$(date '+%F %T')] clinical AF -> HF/STROKE representation sweep"
  echo "Representations: token_mean token_max attn_pool token_transformer"
} | tee "$CHAIN_LOG"

for repr in token_mean token_max attn_pool token_transformer; do
  run_one "$repr" | tee -a "$CHAIN_LOG"
done

python3 - <<'PY' | tee -a "$CHAIN_LOG"
import json
from pathlib import Path

root = Path("modeling/outputs/metrics")
rows = []
for repr_name in ["cls", "token_mean", "token_max", "attn_pool", "token_transformer"]:
    path = root / f"clinical_prognosis_af_5y_hf_stroke_{repr_name}_metrics.json"
    if not path.exists():
        continue
    m = json.loads(path.read_text())
    t = m["test"]
    rows.append((
        repr_name,
        t.get("mean_auroc"),
        t.get("mean_auprc"),
        t.get("hf_auroc"),
        t.get("hf_auprc"),
        t.get("stroke_auroc"),
        t.get("stroke_auprc"),
    ))

print("\nRepresentation sweep test summary")
print("repr,mean_auroc,mean_auprc,hf_auroc,hf_auprc,stroke_auroc,stroke_auprc")
for row in rows:
    print(",".join("" if v is None else (f"{v:.6f}" if isinstance(v, float) else str(v)) for v in row))
if rows:
    best = max(rows, key=lambda r: (r[1] if r[1] is not None else float("-inf")))
    print(f"\nBest by mean AUROC: {best[0]} ({best[1]:.6f})")
PY
