#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Results and Discussion, RQ2 -- applies the fusion weight
#                 locked by 05_fusion/optimize_frozen_fusion_alpha_ukb_validation.py
#                 to Chengdu with no further tuning against community labels.
# Produces      : the Chengdu Fusion rows of Table 1, declared there as T1
#                 AUROC 0.735 / T2 AUROC 0.713 -- the paper's central
#                 deployment-transfer result.
# Checklist ref : 4.12 (paired-bootstrap comparison against validation noise
#                 for the alpha decision, documented in the script's
#                 docstring below).
# CRITICAL, CONFIRMED DISCREPANCY (found by actually running this pipeline
# against the currently available frozen prediction files, see
# ../../DEPLOYMENT.md): recomputing AUROC directly from
# community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_{prevalent,
# incident}_predictions.csv -- the exact files this script and
# 08_evaluation_and_statistics/build_formal_prediction_registry.py both
# point to -- gives 0.677 (T1) and 0.676 (T2), NOT 0.735 / 0.713. This
# reproduces exactly what the project's own pre-submission audit already
# found (experiments_setup_supplement_cn.md, section B1: "the current
# artifact does not support writing Chengdu T1/T2 as 0.735/0.713"). The
# registry script itself prints "WARNING:
# at least one paper claim is not supported by the frozen predictions" when
# run. This is an unresolved issue in the paper as currently written and
# should be resolved (either the checkpoint/prediction file that actually
# produces 0.735/0.713 needs to be located, or Table 1 / the abstract need
# to be corrected) before the paper is finalized.
# =============================================================================
"""Evaluate the documented UKB-frozen Set-MAE + ECG rank fusion in community.

The fusion weights are fixed from UKB validation only (never from community
outcomes). IHD prevalent ECG weight is 0.24 (re-selected via
optimize_frozen_fusion_alpha_ukb_validation.py: argmax UKB-validation top-5%
capture subject to AUROC within 0.005 of the AUROC-optimal 0.60, confirmed by
paired bootstrap to exceed validation noise -- see
community_frozen_fusion/alpha_decision_log_ukb_validation_only.json). IHD
incident ECG weight remains 0.52 -- the same search found a nominally higher
alpha (0.58) but the capture-count improvement did not clear the bootstrap
noise bar, so the original locked value was kept rather than adopting a
grid-search artifact. Community labels are used only after all three scores
have been produced. Rank normalization is unsupervised and is computed once
on the full eligible external cohort, then held fixed for the standard-layout
sensitivity subset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
ECG_ROOT = ROOT / "ecg-image-modeling"
CLIN_DIR = ECG_ROOT / "outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute"
COMMUNITY_CLINICAL = ROOT / "community_data_clean/clinical_features.csv"
COMMUNITY_LABELS = ROOT / "community_data_clean/community_clean_three_labels.csv"
ECG_RESULT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_frozen_qc"


def rank_norm(values: np.ndarray) -> np.ndarray:
    return rankdata(values, method="average") / len(values)


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], score[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), len(values)


def capture_at_budget(y: np.ndarray, score: np.ndarray, budget: float) -> tuple[int, float]:
    n = len(y)
    k = max(1, int(round(n * budget)))
    order = np.argsort(-score)
    top = y[order[:k]]
    captured = int(top.sum())
    total_pos = int(y.sum())
    return captured, (captured / total_pos if total_pos > 0 else float("nan"))


def evaluate(frame: pd.DataFrame, label_col: str, score_col: str, n_boot: int, seed: int) -> dict:
    y = frame[label_col].astype(int).to_numpy()
    score = frame[score_col].astype(float).to_numpy()
    lo, hi, successful = bootstrap_ci(y, score, n_boot, seed)
    result = {
        "n": int(len(frame)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "auroc": float(roc_auc_score(y, score)),
        "auroc_ci_low": lo,
        "auroc_ci_high": hi,
        "auprc": float(average_precision_score(y, score)),
        "bootstrap_successful": successful,
    }
    for budget in (0.01, 0.05, 0.10):
        captured, sens = capture_at_budget(y, score, budget)
        result[f"top{int(budget * 100)}pct_captured"] = captured
        result[f"top{int(budget * 100)}pct_sensitivity"] = sens
    return result


def infer_clinical(device: torch.device) -> pd.DataFrame:
    sys.path.insert(0, str(ECG_ROOT))
    from ecdd.clinical_setmae import (  # noqa: E402
        ClinicalArrayDataset,
        ClinicalMultiTaskModel,
        ClinicalPreprocessor,
        MissingAwareFeatureEncoder,
    )

    labels = pd.read_csv(COMMUNITY_LABELS, usecols=["ecg_id"])
    clinical = pd.read_csv(COMMUNITY_CLINICAL)
    clinical = clinical[clinical["ecg_id"].isin(set(labels["ecg_id"]))].drop_duplicates("ecg_id")
    frame = labels.merge(clinical, on="ecg_id", how="left", validate="one_to_one")

    prep = ClinicalPreprocessor.load(CLIN_DIR / "preprocessor.json")
    ckpt = torch.load(CLIN_DIR / "multitask_best.pt", map_location=device, weights_only=False)
    encoder = MissingAwareFeatureEncoder(n_features=136, d_model=128, n_heads=4, n_layers=3)
    model = ClinicalMultiTaskModel(encoder, n_diseases=2, n_onset_bins=5)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    values, observed = prep.transform(frame)
    loader = torch.utils.data.DataLoader(ClinicalArrayDataset(values, observed), batch_size=512, shuffle=False)
    prevalent, incident = [], []
    with torch.no_grad():
        for vals, obs in loader:
            out = model(vals.to(device), obs.to(device))
            prevalent.append(torch.sigmoid(out["prevalent_logits"][:, 1]).cpu().numpy())
            incident.append(torch.sigmoid(out["incident_logits"][:, 1]).cpu().numpy())
    return pd.DataFrame(
        {
            "ecg_id": frame["ecg_id"],
            "clinical_prevalent_score": np.concatenate(prevalent),
            "clinical_incident_score": np.concatenate(incident),
            "clinical_observed_fraction": observed.mean(axis=1),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["prevalent", "incident"], required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument(
        "--clinical-cache",
        type=Path,
        default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_frozen_fusion/clinical_setmae_scores.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_frozen_fusion",
    )
    parser.add_argument(
        "--alpha-override",
        type=float,
        default=None,
        help=(
            "Use this ECG weight instead of the default 0.60/0.52. Intended only for a value "
            "already locked from UKB-validation-only selection (see "
            "optimize_frozen_fusion_alpha_ukb_validation.py) -- never fit or chosen against "
            "community outcomes."
        ),
    )
    parser.add_argument(
        "--tag-suffix",
        default="",
        help="Appended to the output tag, so an alpha-override run does not overwrite the original.",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.clinical_cache.exists():
        clinical = pd.read_csv(args.clinical_cache)
    else:
        clinical = infer_clinical(device)
        clinical.to_csv(args.clinical_cache, index=False)

    label_col = f"{args.task}_label"
    clinical_col = f"clinical_{args.task}_score"
    alpha = (0.24 if args.task == "prevalent" else 0.52) if args.alpha_override is None else args.alpha_override
    ecg_path = ECG_RESULT_DIR / f"old_sota_{args.task}_frozen_predictions.csv"
    ecg = pd.read_csv(ecg_path, usecols=["ecg_id", "score"]).rename(columns={"score": "ecg_score"})
    labels = pd.read_csv(
        COMMUNITY_LABELS,
        usecols=["ecg_id", "layout_flag", "prevalent_label", "incident_label"],
    )
    frame = labels.merge(clinical, on="ecg_id", how="inner", validate="one_to_one")
    frame = frame.merge(ecg, on="ecg_id", how="inner", validate="one_to_one")
    frame = frame[frame[label_col].notna()].copy()
    if args.task == "incident":
        frame = frame[frame["prevalent_label"].fillna(0).eq(0)].copy()

    # Compute once on the full eligible external cohort without labels.
    frame["fusion_score"] = (
        (1.0 - alpha) * rank_norm(frame[clinical_col].to_numpy(float))
        + alpha * rank_norm(frame["ecg_score"].to_numpy(float))
    )
    standard = frame[frame["layout_flag"].eq("standard")].copy()

    primary, sensitivity = {}, {}
    for idx, (name, score_col) in enumerate(
        [("clinical_setmae", clinical_col), ("ecg_old_sota", "ecg_score"), ("ukb_frozen_rank_fusion", "fusion_score")]
    ):
        primary[name] = evaluate(frame, label_col, score_col, args.n_boot, args.seed + idx)
        sensitivity[name] = evaluate(standard, label_col, score_col, args.n_boot, args.seed + 10 + idx)
    result = {
        "protocol": {
            "fusion_type": "score-level percentile-rank blend",
            "not_cross_attention": True,
            "ecg_weight_alpha_fixed_from_ukb_validation": alpha,
            "community_label_used_for_fit_or_selection": False,
            "rank_normalization": "computed once without labels on full eligible community cohort",
            "incident_eligibility": "prevalent_label == 0" if args.task == "incident" else "not applicable",
        },
        "all_eligible_primary": primary,
        "standard_layout_sensitivity": sensitivity,
    }
    tag = f"ukb_frozen_setmae_ecg_rank_fusion_{args.task}{args.tag_suffix}"
    (args.out_dir / f"{tag}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    frame[
        ["ecg_id", "layout_flag", "prevalent_label", "incident_label", clinical_col, "ecg_score", "fusion_score"]
    ].to_csv(args.out_dir / f"{tag}_predictions.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
