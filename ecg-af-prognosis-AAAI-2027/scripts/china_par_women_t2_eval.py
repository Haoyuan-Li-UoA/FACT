#!/usr/bin/env python3
"""Compute China-PAR (women only -- see configs/china_par_spec.yaml for why
men are blocked) on the Chengdu T2 (5-year incident IHD) cohort, and compare
against the fusion model and the existing RF-CL proxy on the SAME women-only
subset for a fair head-to-head.

Caveats that must travel with every number this script produces:
  - China-PAR predicts a composite ASCVD endpoint (MI/CHD death or stroke),
    not IHD specifically -- broader than our T2 label. This is analogous to
    RF-CL's off-label use in an asymptomatic population; report it the same
    way, not as an exact-endpoint comparison.
  - China-PAR's native horizon is 10 years; T2 is 5 years. The paper's own
    5-year adjustment (used for CIMIC) cites a separate D'Agostino et al.
    method not reproduced in the text we have. Here a constant-hazard
    approximation is used instead: S5_baseline = S10_baseline ** 0.5. This is
    a documented approximation, not the paper's own method.
  - Frozen, single evaluation -- Chengdu is not touched for fitting anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path("__FACT_ROOT__")
RAW_XLSX = ROOT / "community_row_data/community_clinicaldata_with_indices_en.xlsx"
LABELS_CSV = ROOT / "community_data_clean/community_clean_three_labels.csv"
FUSION_PRED = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_incident_predictions.csv"
RFCL_PRED = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/rfcl_sensitivity_chengdu/predictions_full_cohort.csv"
RFCL_REFERENCE_COL = "family_0_dyslip_0_symptom_0_1_score"
OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/risk_stratification"

# Women's coefficients, from configs/china_par_spec.yaml (Yang et al 2016,
# Supplemental Table 1).
COEF = {
    "ln_age": 24.87,
    "ln_treated_sbp": 20.71,
    "ln_untreated_sbp": 19.98,
    "ln_total_cholesterol": 0.06,
    "ln_hdl_c": -0.22,
    "ln_waist_circumference": 1.48,
    "current_smoker": 0.49,
    "diabetes": 0.57,
    "geographic_region_northern": 0.54,
    "ln_age_x_ln_treated_sbp": -4.53,
    "ln_age_x_ln_untreated_sbp": -4.36,
}
MEAN_X_PRIME_B = 117.26
BASELINE_S10 = 0.99
BASELINE_S5_APPROX = BASELINE_S10 ** 0.5


def china_par_women_10y_risk(row: pd.Series) -> float:
    ln_age = np.log(row["age"])
    s = COEF["ln_age"] * ln_age
    if row["antihypertensive_medication"] == 1:
        ln_sbp = np.log(row["sbp"])
        s += COEF["ln_treated_sbp"] * ln_sbp
        s += COEF["ln_age_x_ln_treated_sbp"] * ln_age * ln_sbp
    else:
        ln_sbp = np.log(row["sbp"])
        s += COEF["ln_untreated_sbp"] * ln_sbp
        s += COEF["ln_age_x_ln_untreated_sbp"] * ln_age * ln_sbp
    tc_mgdl = row["tcholesterol"] / 0.0259
    s += COEF["ln_total_cholesterol"] * np.log(tc_mgdl)
    s += COEF["ln_hdl_c"] * np.log(row["HDL-C"])
    s += COEF["ln_waist_circumference"] * np.log(row["waistline"])
    s += COEF["current_smoker"] * (1 if row["smoking"] == 2 else 0)
    s += COEF["diabetes"] * row["diabetes"]
    s += COEF["geographic_region_northern"] * 0  # current_residence is constant 'south' for this cohort
    risk10 = 1 - BASELINE_S10 ** np.exp(s - MEAN_X_PRIME_B)
    risk5_approx = 1 - BASELINE_S5_APPROX ** np.exp(s - MEAN_X_PRIME_B)
    return risk10, risk5_approx


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], score[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)


def main() -> None:
    raw = pd.read_excel(RAW_XLSX)
    labels = pd.read_csv(LABELS_CSV)
    df = labels.merge(raw, on="eid", how="inner", validate="one_to_one")

    # T2 eligibility: baseline-negative for IHD, women only (China-PAR women's
    # equation), complete cases on all required China-PAR inputs.
    df = df[(df["prevalent_label"] == 0) & (df["sex"] == 0)].copy()
    required = ["age", "sbp", "antihypertensive_medication", "tcholesterol", "HDL-C", "waistline", "smoking", "diabetes", "incident_label"]
    df = df.dropna(subset=required).copy()

    risks = df.apply(china_par_women_10y_risk, axis=1, result_type="expand")
    df["china_par_10y"], df["china_par_5y_approx"] = risks[0], risks[1]

    y = df["incident_label"].astype(int).to_numpy()
    n, positives = len(df), int(y.sum())

    # Merge in fusion + RF-CL scores for the SAME women-only eligible subset.
    fusion = pd.read_csv(FUSION_PRED, usecols=["ecg_id", "fusion_score"])
    rfcl = pd.read_csv(RFCL_PRED, usecols=["ecg_id", RFCL_REFERENCE_COL])
    df2 = df.merge(fusion, on="ecg_id", how="inner").merge(rfcl, on="ecg_id", how="inner")
    y2 = df2["incident_label"].astype(int).to_numpy()

    result = {
        "cohort": {"description": "Chengdu T2, women only, China-PAR-complete-case", "n": n, "positives": positives},
        "note": (
            "China-PAR predicts a composite ASCVD endpoint (MI/CHD death or stroke), broader than "
            "the IHD-only T2 label -- off-label comparison, analogous to RF-CL's use here. 5-year "
            "risk uses a constant-hazard sqrt approximation of the paper's 10-year baseline survival, "
            "not the paper's own (unavailable) 5-year recalibration method."
        ),
        "china_par_5y_approx": {
            "auroc": None, "auroc_ci": None, "auprc": None,
        },
    }

    for score_col, key in [("china_par_5y_approx", "china_par_5y_approx"), ("china_par_10y", "china_par_10y")]:
        auc = float(roc_auc_score(y, df[score_col]))
        lo, hi, nb = bootstrap_auc_ci(y, df[score_col].to_numpy(), 2000, hash(key) % (2**31))
        result[key] = {"n": n, "positives": positives, "auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi, "auprc": float(average_precision_score(y, df[score_col]))}

    n2, pos2 = len(df2), int(y2.sum())
    for score_col, key in [("fusion_score", "fusion_same_subset"), (RFCL_REFERENCE_COL, "rfcl_proxy_same_subset"), ("china_par_5y_approx", "china_par_5y_approx_same_subset")]:
        auc = float(roc_auc_score(y2, df2[score_col]))
        lo, hi, nb = bootstrap_auc_ci(y2, df2[score_col].to_numpy(float), 2000, hash(key) % (2**31))
        result[key] = {"n": n2, "positives": pos2, "auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "t2_china_par_women.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
