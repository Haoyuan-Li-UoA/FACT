#!/usr/bin/env python3
"""NRI (continuous + categorical) and IDI: fusion model vs RF-CL reference-
scenario proxy, on the frozen Chengdu external-validation cohort.

Standard definitions (Pencina et al. 2008, Stat Med):
  Continuous NRI = [P(new>ref | event) - P(new<ref | event)]
                  + [P(new<ref | non-event) - P(new>ref | non-event)]
  Categorical NRI: same idea, using tertile risk categories (reuses the exact
    tertile boundaries from risk_stratification_vs_rfcl.py for consistency).
  IDI = (mean_p_new[event]-mean_p_new[non-event]) - (mean_p_ref[event]-mean_p_ref[non-event])
    -- requires calibrated probabilities, not raw rank/weighted scores, so
    both models are put through 5-fold stratified out-of-fold intercept+slope
    logistic recalibration on Chengdu (same OOF discipline as the existing
    social-impact calibration analysis: nobody's own outcome is used to
    calibrate their own probability). This is local recalibration for metric
    computation only -- it does not feed back into the frozen model weights.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path("__FACT_ROOT__/ecg-af-prognosis-AAAI-2027/experiments/results")
FUSION_PRED = ROOT / "community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_prevalent_predictions.csv"
RFCL_PRED = ROOT / "rfcl_sensitivity_chengdu/predictions_full_cohort.csv"
OOF_FUSION_PROB = ROOT / "social_impact/recalibrated_predictions_oof.csv"
RFCL_REFERENCE_COL = "family_0_dyslip_0_symptom_0_1_score"
OUT_DIR = ROOT / "risk_stratification"


def oof_recalibrate(y: np.ndarray, score: np.ndarray, seed: int, folds: int = 5) -> np.ndarray:
    """5-fold stratified out-of-fold intercept+slope logistic recalibration."""
    prob = np.zeros_like(score, dtype=float)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    z = (score - score.mean()) / score.std()
    for train_idx, test_idx in skf.split(z, y):
        lr = LogisticRegression(penalty=None)
        lr.fit(z[train_idx].reshape(-1, 1), y[train_idx])
        prob[test_idx] = lr.predict_proba(z[test_idx].reshape(-1, 1))[:, 1]
    return prob


def continuous_nri(y: np.ndarray, new: np.ndarray, ref: np.ndarray) -> float:
    ev, nv = y == 1, y == 0
    up_ev = (new[ev] > ref[ev]).mean()
    down_ev = (new[ev] < ref[ev]).mean()
    down_nv = (new[nv] < ref[nv]).mean()
    up_nv = (new[nv] > ref[nv]).mean()
    return float((up_ev - down_ev) + (down_nv - up_nv))


def categorical_nri(y: np.ndarray, new_tier: np.ndarray, ref_tier: np.ndarray) -> float:
    order = {"low": 0, "mid": 1, "high": 2}
    new_rank = np.array([order[t] for t in new_tier])
    ref_rank = np.array([order[t] for t in ref_tier])
    ev, nv = y == 1, y == 0
    up_ev = (new_rank[ev] > ref_rank[ev]).mean()
    down_ev = (new_rank[ev] < ref_rank[ev]).mean()
    down_nv = (new_rank[nv] < ref_rank[nv]).mean()
    up_nv = (new_rank[nv] > ref_rank[nv]).mean()
    return float((up_ev - down_ev) + (down_nv - up_nv))


def tertile_tier(score: np.ndarray) -> np.ndarray:
    q1, q2 = np.percentile(score, [100 / 3, 200 / 3])
    return np.where(score <= q1, "low", np.where(score <= q2, "mid", "high"))


def idi(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray) -> float:
    ev, nv = y == 1, y == 0
    return float((p_new[ev].mean() - p_new[nv].mean()) - (p_ref[ev].mean() - p_ref[nv].mean()))


def bootstrap(fn, n_boot: int, seed: int, *arrays) -> dict:
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = [a[idx] for a in arrays]
        if len(np.unique(sample[0])) < 2:
            continue
        vals.append(fn(*sample))
    vals = np.array(vals)
    return {
        "point": float(fn(*arrays)),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "excludes_zero": bool(np.percentile(vals, 2.5) > 0 or np.percentile(vals, 97.5) < 0),
        "n_boot_valid": int(len(vals)),
    }


def main() -> None:
    fusion = pd.read_csv(FUSION_PRED, usecols=["ecg_id", "prevalent_label", "fusion_score"])
    rfcl = pd.read_csv(RFCL_PRED, usecols=["ecg_id", RFCL_REFERENCE_COL])
    df = fusion.merge(rfcl, on="ecg_id", how="inner", validate="one_to_one")
    df = df.dropna(subset=["prevalent_label", "fusion_score", RFCL_REFERENCE_COL]).reset_index(drop=True)
    y = df["prevalent_label"].astype(int).to_numpy()
    fusion_score = df["fusion_score"].to_numpy(float)
    rfcl_score = df[RFCL_REFERENCE_COL].to_numpy(float)

    # --- probabilities for IDI: OOF recalibration for both models ---
    oof = pd.read_csv(OOF_FUSION_PROB)
    oof_t1 = oof[oof.task == "T1_prevalent"][["ecg_id", "fusion_intercept_recal_oof"]]
    df2 = df.merge(oof_t1, on="ecg_id", how="left")
    have_oof = df2["fusion_intercept_recal_oof"].notna()
    p_fusion = df2["fusion_intercept_recal_oof"].to_numpy(float)
    p_rfcl = oof_recalibrate(y, rfcl_score, seed=20260721)

    tier_fusion = tertile_tier(fusion_score)
    tier_rfcl = tertile_tier(rfcl_score)

    sub = have_oof.to_numpy()
    y_sub, p_fusion_sub, p_rfcl_sub = y[sub], p_fusion[sub], p_rfcl[sub]

    result = {
        "cohort": {"n": int(len(df)), "positives": int(y.sum()), "n_with_oof_fusion_prob": int(have_oof.sum())},
        "rfcl_reference_scenario": RFCL_REFERENCE_COL,
        "note": (
            "Continuous NRI and IDI both compare OOF-recalibrated probabilities (same scale for "
            "both models), not the raw fusion rank-score vs RF-CL point-score directly -- those "
            "live on different, non-comparable scales."
        ),
        # continuous NRI compares each person's change in *probability* between models,
        # not raw scores which are on incomparable scales (rank-blend vs point-sum).
        "continuous_nri_fusion_vs_rfcl": bootstrap(continuous_nri, 4000, 1, y_sub, p_fusion_sub, p_rfcl_sub),
        "categorical_nri_fusion_vs_rfcl_tertiles": bootstrap(
            lambda yb, fb, rb: categorical_nri(yb, tertile_tier(fb), tertile_tier(rb)), 4000, 2, y, fusion_score, rfcl_score
        ),
        "idi_fusion_vs_rfcl": bootstrap(idi, 4000, 3, y_sub, p_fusion_sub, p_rfcl_sub),
    }
    if not have_oof.all():
        result["idi_note"] = f"{int((~have_oof).sum())} rows lacked an OOF fusion probability and were excluded from continuous NRI and IDI."

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "t1_prevalent_nri_idi.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
