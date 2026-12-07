#!/usr/bin/env bash
# Train single-task MLP heads on from-scratch HeartLang features.
# 6 tasks x 2 pooling = 12 runs. Each task gets its own head (no mixing).
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON=__FACT_HOME__/miniconda3/envs/ecdd/bin/python
SCRIPT=ecg-signal-modeling/scripts/train_heartlang_signal_heads.py
FEAT_MM=ecg-signal-modeling/outputs/features/heartlang_scratch_community_ukb_features.npz
FEAT_CLS=ecg-signal-modeling/outputs/features/heartlang_scratch_community_ukb_features_cls.npz

run_task() {
    local task=$1
    local feat=$2
    local tag=$3
    local metric=$4
    echo "=== [${tag}] task=${task} metric=${metric} ==="
    $PYTHON $SCRIPT \
        --task "$task" \
        --features "$feat" \
        --out-tag "$tag" \
        --select-metric "$metric" \
        --epochs 100 \
        --patience 10 \
        --batch-size 512 \
        --lr 1e-3 \
        --weight-decay 1e-4 \
        --hidden 256 \
        --dropout 0.2 \
        --device cuda \
        --seed 42
    echo "--- done: ${tag} ---"
}

# ── cls_meanmax features (2304-d) ──────────────────────────────────────────
run_task af_prevalent  "$FEAT_MM"  scratch_cls_meanmax_af_prevalent  auroc
run_task ihd_prevalent "$FEAT_MM"  scratch_cls_meanmax_ihd_prevalent auroc
run_task af_5y         "$FEAT_MM"  scratch_cls_meanmax_af_5y         auroc
run_task ihd_5y        "$FEAT_MM"  scratch_cls_meanmax_ihd_5y        auroc
run_task af_hf         "$FEAT_MM"  scratch_cls_meanmax_af_hf         auprc
run_task ihd_death     "$FEAT_MM"  scratch_cls_meanmax_ihd_death     auprc

# ── cls-only features (768-d) ──────────────────────────────────────────────
run_task af_prevalent  "$FEAT_CLS" scratch_cls_af_prevalent          auroc
run_task ihd_prevalent "$FEAT_CLS" scratch_cls_ihd_prevalent         auroc
run_task af_5y         "$FEAT_CLS" scratch_cls_af_5y                 auroc
run_task ihd_5y        "$FEAT_CLS" scratch_cls_ihd_5y                auroc
run_task af_hf         "$FEAT_CLS" scratch_cls_af_hf                 auprc
run_task ihd_death     "$FEAT_CLS" scratch_cls_ihd_death             auprc

echo ""
echo "All 12 heads done. Metrics in ecg-signal-modeling/outputs/metrics/"
