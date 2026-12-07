#!/usr/bin/env bash
# Run ECG intra-modal fusion experiments (6 tasks × 3 variants).
#
# Variants:
#   full     = 12-lead global + 12×1-lead per-lead + handcrafted
#   no_hc    = 12-lead global + 12×1-lead per-lead  (ablation: remove HC)
#   no_1lead = 12-lead global + handcrafted          (ablation: remove per-lead)
#
# Each task is trained independently.
set -e

PY=__FACT_HOME__/miniconda3/envs/ecdd/bin/python
SCRIPT=$(dirname "$0")/train_ecg_fusion.py
LOGDIR=__FACT_ROOT__/ecg-signal-modeling/outputs/fusion/logs
mkdir -p "$LOGDIR"

TASKS=(af_prevalent ihd_prevalent af_5y ihd_5y af_hf ihd_death)
VARIANTS=("" "--no-hc" "--no-1lead")
VARIANT_NAMES=(full no_hc no_1lead)

for task in "${TASKS[@]}"; do
    for i in "${!VARIANTS[@]}"; do
        variant_flag="${VARIANTS[$i]}"
        variant_name="${VARIANT_NAMES[$i]}"
        LOG="$LOGDIR/${task}_${variant_name}.log"

        echo "=============================="
        echo "Task: $task  Variant: $variant_name"
        echo "=============================="

        $PY "$SCRIPT" --task "$task" $variant_flag 2>&1 | tee "$LOG"
        echo ""
    done
done

echo ""
echo "=== Fusion Experiment Summary ==="
$PY - <<'EOF'
import json
from pathlib import Path

OUT = Path("__FACT_ROOT__/ecg-signal-modeling/outputs/fusion")
TASK_ORDER  = ["af_prevalent", "ihd_prevalent", "af_5y", "ihd_5y", "af_hf", "ihd_death"]
VARIANT_ORDER = ["full", "no_hc", "no_1lead"]

data = {}
for f in OUT.glob("*_metrics.json"):
    m = json.loads(f.read_text())
    key = (m.get("task"), m.get("variant"))
    data[key] = m

header = f"{'Task':<20} {'Full AUROC':>12}  {'No-HC AUROC':>12}  {'No-1lead AUROC':>14}  {'Full AUPRC':>10}"
print(header)
print("-" * len(header))
for task in TASK_ORDER:
    row_parts = [f"{task:<20}"]
    for variant in VARIANT_ORDER:
        m = data.get((task, variant), {})
        auroc = m.get("test_AUROC")
        ci    = m.get("test_AUROC_CI", [None, None])
        if auroc is not None:
            row_parts.append(f"  {auroc:.4f}({ci[0]:.3f}-{ci[1]:.3f})")
        else:
            row_parts.append(f"  {'N/A':>22}")
    full = data.get((task, "full"), {})
    auprc = full.get("test_AUPRC")
    row_parts.append(f"  {auprc:.4f}" if auprc else "  N/A")
    print("".join(row_parts))
EOF
