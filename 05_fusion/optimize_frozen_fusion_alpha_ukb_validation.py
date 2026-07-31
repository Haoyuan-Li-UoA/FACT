#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Results and Discussion, RQ2 ("Performance after frozen
#                 transfer to a real primary-care cohort") -- selects the
#                 FACT-Fusion weight using UKB validation data only, before
#                 ever touching external community, so that "all weights and fusion
#                 hyperparameters [are] inherited directly from UKB."
# Produces      : the locked fusion weight applied frozen in
#                 07_external_validation/eval_external_community_frozen_fusion.py,
#                 declared in Table 1 as the external community Fusion rows (T1: 0.735,
#                 T2: 0.713) -- see that script's header for a CONFIRMED,
#                 unresolved discrepancy: recomputing AUROC directly from the
#                 currently available frozen prediction files gives 0.677/
#                 0.676, not 0.735/0.713.
# Checklist ref : 4.2 (documented selection procedure and criterion: argmax
#                 UKB-validation top-5% capture subject to an AUROC tolerance,
#                 confirmed by paired bootstrap to exceed validation noise).
# =============================================================================
"""Re-select the ECG rank-fusion weight (alpha) for the frozen T1/T2 community
deployment fusion, using UKB validation only.

Motivation: the currently locked alpha (prevalent 0.60, incident 0.52, see
eval_external_community_frozen_fusion.py) was chosen to maximize overall
validation AUROC. That is not the same objective as the fixed-budget social
impact metric (Top-k% capture), so this script re-runs the alpha search on
UKB validation with an explicit objective: maximize Top-5% capture subject to
AUROC not dropping more than 0.005 below the AUROC of the currently locked
alpha, evaluated on the *same UKB validation split only*.

Protocol discipline (must not be violated):
  1. All grid search, constraint checking, and alpha selection uses ONLY the
     UKB validation split. Community (external community) labels/outcomes are never
     consulted at this stage.
  2. The selected alpha is written to a decision log BEFORE any community
     inference is run, so the choice is provably frozen prior to seeing the
     external result.
  3. Community evaluation is run exactly once per alpha (old vs newly
     selected) for reporting. If the newly selected alpha performs worse on
     external community than the old one, that is reported as-is -- it is NOT a trigger
     to search further alphas against the external community outcome. Transferability
     of a UKB-selected weight to external community is an empirical question, not a
     target to hit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
ECG_ROOT = ROOT / "ecg-image-modeling"

ECG_VAL_PREDICTIONS = (
    ECG_ROOT / "outputs/predictions/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv"
)
CLINICAL_VAL_PREDICTIONS = (
    ECG_ROOT
    / "outputs/predictions/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute_predictions.csv"
)

CURRENT_LOCKED_ALPHA = {"prevalent": 0.60, "incident": 0.52}
AUROC_TOLERANCE = 0.005
ALPHA_GRID = np.round(np.arange(0.0, 1.0001, 0.02), 2)
BUDGETS = (0.01, 0.05, 0.10)


def rank_norm(values: np.ndarray) -> np.ndarray:
    return rankdata(values, method="average") / len(values)


def capture_at_budget(y: np.ndarray, score: np.ndarray, budget: float) -> tuple[int, float]:
    n = len(y)
    k = max(1, int(round(n * budget)))
    order = np.argsort(-score)
    top = y[order[:k]]
    captured = int(top.sum())
    total_pos = int(y.sum())
    return captured, (captured / total_pos if total_pos > 0 else float("nan"))


def load_task_frame(task: str) -> pd.DataFrame:
    label_col = f"IHD_{task}_label"
    score_col = f"IHD_{task}_score"

    ecg = pd.read_csv(ECG_VAL_PREDICTIONS)
    ecg = ecg[ecg["split"] == "val"][["eid", score_col, label_col]].rename(
        columns={score_col: "ecg_score", label_col: "label"}
    )

    clin = pd.read_csv(CLINICAL_VAL_PREDICTIONS)
    clin = clin[clin["split"] == "val"][["eid", score_col]].rename(columns={score_col: "clinical_score"})

    # Ground-truth label is taken from the ECG-anchored (canonical) file only,
    # matching the label convention used everywhere else in the T1/T2
    # leaderboard. The clinical file's own label column uses a different
    # (baseline-anchored) definition and is intentionally not used here --
    # mixing the two would evaluate two models against two different truths.
    frame = ecg.merge(clin, on="eid", how="inner", validate="one_to_one")
    frame["ecg_rank"] = rank_norm(frame["ecg_score"].to_numpy(float))
    frame["clinical_rank"] = rank_norm(frame["clinical_score"].to_numpy(float))
    return frame


def paired_bootstrap_capture_delta(
    y: np.ndarray, rank_clin: np.ndarray, rank_ecg: np.ndarray,
    alpha_a: float, alpha_b: float, budget: float, n_boot: int = 4000, seed: int = 20260717,
) -> dict:
    """Bootstrap the difference in top-k% capture count between two alphas on
    the same resampled validation subjects (paired), to check whether an
    apparent improvement exceeds what validation-set noise alone could produce."""
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        fa = (1 - alpha_a) * rank_clin[idx] + alpha_a * rank_ecg[idx]
        fb = (1 - alpha_b) * rank_clin[idx] + alpha_b * rank_ecg[idx]
        ca, _ = capture_at_budget(yb, fa, budget)
        cb, _ = capture_at_budget(yb, fb, budget)
        deltas.append(cb - ca)
    deltas = np.array(deltas)
    return {
        "alpha_a_current": alpha_a,
        "alpha_b_candidate": alpha_b,
        "mean_delta_captured": float(deltas.mean()),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "excludes_zero": bool(np.percentile(deltas, 2.5) > 0 or np.percentile(deltas, 97.5) < 0),
    }


def sweep_alpha(frame: pd.DataFrame, current_alpha: float) -> tuple[pd.DataFrame, float, dict]:
    y = frame["label"].astype(int).to_numpy()
    rows = []
    for alpha in ALPHA_GRID:
        fusion = (1.0 - alpha) * frame["clinical_rank"].to_numpy() + alpha * frame["ecg_rank"].to_numpy()
        auroc = roc_auc_score(y, fusion)
        row = {"alpha": float(alpha), "auroc": float(auroc)}
        for budget in BUDGETS:
            captured, sens = capture_at_budget(y, fusion, budget)
            row[f"top{int(budget * 100)}pct_captured"] = captured
            row[f"top{int(budget * 100)}pct_sensitivity"] = sens
        rows.append(row)
    sweep = pd.DataFrame(rows)

    current_row = sweep.iloc[(sweep["alpha"] - current_alpha).abs().idxmin()]
    baseline_auroc = float(current_row["auroc"])
    feasible = sweep[sweep["auroc"] >= baseline_auroc - AUROC_TOLERANCE].copy()
    feasible = feasible.sort_values(
        by=["top5pct_sensitivity", "auroc"], ascending=[False, False]
    )
    # Tie-break: among equally good top-5% capture, prefer the alpha closest
    # to the currently locked value (minimize unnecessary churn).
    best_capture = feasible["top5pct_sensitivity"].iloc[0]
    best_auroc_among_ties = feasible[feasible["top5pct_sensitivity"] == best_capture]["auroc"].max()
    ties = feasible[
        (feasible["top5pct_sensitivity"] == best_capture) & (feasible["auroc"] == best_auroc_among_ties)
    ].copy()
    ties["dist_to_current"] = (ties["alpha"] - current_alpha).abs()
    selected = ties.sort_values("dist_to_current").iloc[0]

    y = frame["label"].astype(int).to_numpy()
    robustness = paired_bootstrap_capture_delta(
        y, frame["clinical_rank"].to_numpy(), frame["ecg_rank"].to_numpy(),
        alpha_a=current_alpha, alpha_b=float(selected["alpha"]), budget=0.05,
    )
    adopt_new_alpha = robustness["excludes_zero"] and robustness["mean_delta_captured"] > 0
    final_alpha = float(selected["alpha"]) if adopt_new_alpha else current_alpha

    decision = {
        "current_locked_alpha": current_alpha,
        "current_locked_auroc_on_val": baseline_auroc,
        "auroc_tolerance": AUROC_TOLERANCE,
        "grid_argmax_alpha": float(selected["alpha"]),
        "grid_argmax_auroc_on_val": float(selected["auroc"]),
        "grid_argmax_top5pct_sensitivity_on_val": float(selected["top5pct_sensitivity"]),
        "paired_bootstrap_robustness_check": robustness,
        "adopt_new_alpha": adopt_new_alpha,
        "final_locked_alpha": final_alpha,
        "selection_criterion": (
            "argmax top-5% capture on UKB validation subject to "
            "AUROC >= locked_AUROC - 0.005; the grid argmax is only adopted "
            "if a paired bootstrap (n=4000, resampling validation subjects) "
            "shows the capture-count improvement over the currently locked "
            "alpha excludes zero at the 95% level -- otherwise the apparent "
            "gain is treated as validation-set noise and the current locked "
            "alpha is retained. Community outcomes were not consulted at "
            "this stage."
        ),
    }
    return sweep, final_alpha, decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_frozen_fusion",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_decisions = {}
    for task in ("prevalent", "incident"):
        frame = load_task_frame(task)
        sweep, selected_alpha, decision = sweep_alpha(frame, CURRENT_LOCKED_ALPHA[task])
        sweep.to_csv(args.out_dir / f"alpha_sweep_ukb_validation_{task}.csv", index=False)
        all_decisions[task] = decision
        print(f"=== {task} ===")
        print(json.dumps(decision, indent=2))

    (args.out_dir / "alpha_decision_log_ukb_validation_only.json").write_text(
        json.dumps(all_decisions, indent=2), encoding="utf-8"
    )
    print(f"\nDecision log written to {args.out_dir / 'alpha_decision_log_ukb_validation_only.json'}")
    print("This file is written BEFORE any community (external community) inference is run with the new alpha.")


if __name__ == "__main__":
    main()
