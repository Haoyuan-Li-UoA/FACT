#!/usr/bin/env bash
# Run MLP and LeadAttn baselines on all 7 handcrafted-feature tasks.
# Logs per experiment in outputs/handcrafted_nn/logs/
set -e

PY=__FACT_HOME__/miniconda3/envs/ecdd/bin/python
SCRIPT=$(dirname "$0")/train_handcrafted_nn.py
LOGDIR=__FACT_ROOT__/ecg-signal-modeling/outputs/handcrafted_nn/logs
mkdir -p "$LOGDIR"

UKB_TASKS=(prevalent_af prevalent_ihd incident_af incident_ihd af_hf_prog ihd_death_prog)
ARCHS=(mlp lead_attn)

for task in "${UKB_TASKS[@]}"; do
    for arch in "${ARCHS[@]}"; do
        LOG="$LOGDIR/${task}_${arch}.log"
        echo "==============================" | tee "$LOG"
        echo "Task: $task  Arch: $arch" | tee -a "$LOG"
        echo "==============================" | tee -a "$LOG"
        $PY "$SCRIPT" --task "$task" --arch "$arch" 2>&1 | tee -a "$LOG"
        echo "" | tee -a "$LOG"
    done
done

# CODE-15 transfer (loads 2GB features, runs last)
for arch in "${ARCHS[@]}"; do
    LOG="$LOGDIR/code15_transfer_${arch}.log"
    echo "==============================" | tee "$LOG"
    echo "Task: code15_transfer  Arch: $arch" | tee -a "$LOG"
    echo "==============================" | tee -a "$LOG"
    $PY "$SCRIPT" --task code15_transfer --arch "$arch" 2>&1 | tee -a "$LOG"
    echo "" | tee -a "$LOG"
done

echo "=== All done. Summary ==="
$PY - <<'EOF'
import json
from pathlib import Path

OUT_DIR = Path("__FACT_ROOT__/ecg-signal-modeling/outputs/handcrafted_nn")
rows = []
for f in sorted(OUT_DIR.glob("*_metrics.json")):
    m = json.load(open(f))
    rows.append((
        m.get("task", "?")[:45],
        m.get("arch", "?"),
        m.get("test_AUROC") or float("nan"),
        m.get("test_AUROC_CI") or [float("nan"), float("nan")],
        m.get("test_AUPRC") or float("nan"),
    ))

header = f"{'Task':<46} {'Arch':<10} {'AUROC':>6}  {'95% CI':^15}  {'AUPRC':>6}"
print(header)
print("-" * len(header))
for task, arch, auroc, ci, auprc in rows:
    ci_str = f"{ci[0]:.3f}–{ci[1]:.3f}" if ci[0] == ci[0] else "N/A"
    auroc_s = f"{auroc:.4f}" if auroc == auroc else "N/A"
    auprc_s = f"{auprc:.4f}" if auprc == auprc else "N/A"
    print(f"{task:<46} {arch:<10} {auroc_s:>6}  {ci_str:^15}  {auprc_s:>6}")
EOF
