"""
Step 2f: finalize SDH features from the SDH paper and verify calculated indicators.

Definitions are taken from:
  ukb_clinical_row/1-s2.0-S2666756824001168-mmc1.pdf
  Supplementary Table 1 and Supplementary Methods, especially PDF pages 10 and 34.

This step:
  1. Re-codes directly derivable SDH binary variables in the paper's direction
     (1 = disadvantaged level, 0 = advantaged/reference level).
  2. Updates ukb_all/lifestyle_social.csv, clinical_features_raw.csv,
     clinical_features_imputed.csv, and both clean cohort CSVs.
  3. Writes a report for SDH features that cannot be derived from currently
     downloaded UKB fields.
  4. Verifies that supplemental calculated indicators from the .doc file exist.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from step2d_build_ukb_all_features import (  # noqa: E402
    ROOT, BASE, CLEAN, OUT, TARGET_CLEAN_FILES,
    read_csv_any, normalize_eid, write_atomic,
    vectorized_label_stratified_impute,
)


SDH_COLUMNS = [
    "Household_income",
    "Employment_status",
    "Education_attainment",
    "Natural_environment",
    "Race_ethnicity_black",
    "Social_support",
    "Social_activity",
    "Living_alone_with_partners",
]

UNAVAILABLE_SDH = {
    "family_history_cvd": "UKB parental/sibling disease history fields such as p20107/p20110 were not downloaded.",
    "Psychological_flag": "Requires mental health diagnoses or GHQ/PHQ/CIDI-style fields; F-code first occurrences and psychological questionnaire fields are not available.",
    "Emotional_distress": "Requires psychological distress questionnaire fields; no direct downloaded field was found.",
    "Income_quality": "Requires IMD income deprivation score; only Townsend deprivation and living environment score are available.",
    "Education_quality": "Requires IMD education deprivation score; not downloaded.",
    "Healthcare": "Requires IMD health/healthcare deprivation score; not downloaded.",
    "Accommodation_stability": "Requires home ownership/rent/accommodation tenure fields such as UKB p670/p680; not downloaded.",
    "Housing_quality": "Requires IMD housing deprivation score; not downloaded.",
    "Local_crime_rate": "Requires IMD/local crime score or ONS crime data; not downloaded.",
}

DOC_CALCULATED_COLUMNS = [
    "pni", "conut", "gnri", "bmr_mifflin", "sii",
    "arteriosclerosis_index", "atherogenic_index_plasma", "mets_ir",
    "ldl_hdl_ratio", "neutrophil_lymphocyte_ratio", "tg_hdl_ratio_mgdl",
    "waist_height_ratio", "cardiometabolic_index", "glucose_disposal_rate",
    "bri", "glu_mgdl", "tg_mgdl", "ldl_mgdl", "hdl_mgdl",
    "totalcholesterol_mgdl", "hba1c_mgdl", "hba1c_percent",
]


def _income_disadvantaged(value) -> float:
    """1 = household income < GBP 31,000; 0 = GBP 31,000 or higher."""
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower().replace(",", "")
    if v in {"", "nan", "do not know", "prefer not to answer"}:
        return np.nan
    # In the source, numeric code 1 appears as the undecoded < GBP 18,000 bin.
    if v in {"1", "less than 18000", "<18000", "less than £18000"}:
        return 1.0
    if "18000 to 30999" in v:
        return 1.0
    if any(x in v for x in ["31000 to 51999", "52000 to 100000", "greater than 100000"]):
        return 0.0
    return np.nan


def _education_disadvantaged(value) -> float:
    """1 = lower than college; 0 = college or university degree present."""
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    if v in {"", "nan", "prefer not to answer"}:
        return np.nan
    return 0.0 if "college or university degree" in v else 1.0


def _employment_disadvantaged(value) -> float:
    """1 = unemployed; 0 = employed, retired, or student."""
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    if v in {"", "nan", "prefer not to answer", "none of the above"}:
        return np.nan
    if "unemployed" in v:
        return 1.0
    if any(x in v for x in ["in paid employment", "self-employed", "retired", "student"]):
        return 0.0
    return np.nan


def _race_black(value) -> float:
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    if v in {"", "nan", "prefer not to answer", "do not know"}:
        return np.nan
    black_terms = ["black", "caribbean", "african"]
    return 1.0 if any(x in v for x in black_terms) else 0.0


def build_sdh_features() -> pd.DataFrame:
    demo = read_csv_any(BASE / "基线变量.csv")
    demo = normalize_eid(demo)
    demo = demo.rename(columns={
        "income11823135241005": "household_income_raw",
        "Qualifications | Instance 0": "education_qualifications",
        "Ethnic background | Instance 0": "ethnic_background",
    })
    out = demo[["eid", "household_income_raw", "education_qualifications", "ethnic_background"]].copy()
    out["Household_income"] = out["household_income_raw"].map(_income_disadvantaged)
    out["Education_attainment"] = out["education_qualifications"].map(_education_disadvantaged)
    out["Race_ethnicity_black"] = out["ethnic_background"].map(_race_black)

    work = read_csv_any(BASE / "工作状态_participant.csv").rename(columns={
        "p6142_i0": "employment_status_full",
    })
    work = normalize_eid(work[["eid", "employment_status_full"]])
    work["Employment_status"] = work["employment_status_full"].map(_employment_disadvantaged)
    out = out.merge(work, on="eid", how="outer")

    env_path = BASE / "居家环境噪音.csv"
    env = read_csv_any(env_path).rename(columns={
        "Participant ID": "eid",
        "Natural environment percentage, buffer 1000m | Instance 0": "natural_env_pct_1km",
    })
    env = normalize_eid(env[["eid", "natural_env_pct_1km"]])
    threshold = pd.to_numeric(env["natural_env_pct_1km"], errors="coerce").median()
    env["Natural_environment"] = np.where(
        pd.to_numeric(env["natural_env_pct_1km"], errors="coerce").notna(),
        (pd.to_numeric(env["natural_env_pct_1km"], errors="coerce") < threshold).astype(float),
        np.nan,
    )
    out = out.merge(env[["eid", "Natural_environment"]], on="eid", how="outer")

    # Social support and activity already exist in ukb_all/lifestyle_social.csv.
    lifestyle_path = OUT / "lifestyle_social.csv"
    if lifestyle_path.exists():
        ls = read_csv_any(lifestyle_path)
        keep = [c for c in ["eid", "social_support_raw", "social_activity", "living_alone"] if c in ls.columns]
        ls = normalize_eid(ls[keep])
        if "social_support_raw" in ls.columns:
            # Current social_support_raw: 1 = able to confide; paper-style flag uses 1 = disadvantaged/low support.
            ls["Social_support"] = np.where(ls["social_support_raw"].notna(), 1 - pd.to_numeric(ls["social_support_raw"], errors="coerce"), np.nan)
        if "social_activity" in ls.columns:
            ls["Social_activity"] = pd.to_numeric(ls["social_activity"], errors="coerce")
        if "living_alone" in ls.columns:
            ls["Living_alone_with_partners"] = pd.to_numeric(ls["living_alone"], errors="coerce")
        out = out.merge(
            ls[[c for c in ["eid", "Social_support", "Social_activity", "Living_alone_with_partners"] if c in ls.columns]],
            on="eid",
            how="outer",
        )

    # Backward-compatible lower-case flags, now in the same 1=disadvantaged direction.
    out["household_income_flag"] = out["Household_income"]
    out["education_flag"] = out["Education_attainment"]
    out["ethnic_black"] = out["Race_ethnicity_black"]
    return normalize_eid(out)


def merge_sdh_into_file(path: Path, sdh: pd.DataFrame, impute: bool = False) -> tuple[int, int, int, int]:
    df = read_csv_any(path)
    before = df.shape
    drop_cols = [c for c in sdh.columns if c in df.columns and c != "eid"]
    df = df.drop(columns=drop_cols).merge(sdh, on="eid", how="left")

    if impute:
        label_cols = [c for c in ["High_Blood_Pressure", "Diabetes", "IHD", "AF", "HBP", "DM"] if c in df.columns]
        protected = {"eid", "ECG_Date", "UKB_Assessment_Date", "years_to_IHD", "years_to_AF"}
        date_cols = {c for c in df.columns if "Date" in c or "date" in c}
        feat_cols = [c for c in df.columns if c not in protected and c not in label_cols and c not in date_cols]
        int_cols = [c for c in feat_cols if c in set(SDH_COLUMNS + ["household_income_flag", "education_flag", "ethnic_black"])]
        df = vectorized_label_stratified_impute(df, label_cols, feat_cols, int_cols)

    write_atomic(df, path)
    return before[0], before[1], df.shape[0], df.shape[1]


def update_ukb_all(sdh: pd.DataFrame) -> list[tuple[str, tuple[int, int, int, int]]]:
    targets = [
        OUT / "lifestyle_social.csv",
        OUT / "clinical_features_raw.csv",
        OUT / "clinical_features_imputed.csv",
    ]
    results = []
    for path in targets:
        results.append((path.name, merge_sdh_into_file(path, sdh, impute=(path.name.endswith("imputed.csv")))))
    return results


def update_clean(sdh: pd.DataFrame) -> list[tuple[str, tuple[int, int, int, int]]]:
    results = []
    for path in TARGET_CLEAN_FILES:
        results.append((path.name, merge_sdh_into_file(path, sdh, impute=True)))
    return results


def write_reports(sdh: pd.DataFrame) -> None:
    rows = []
    for col in SDH_COLUMNS + ["household_income_flag", "education_flag", "ethnic_black"]:
        if col in sdh.columns:
            rows.append({
                "feature": col,
                "non_null": int(sdh[col].notna().sum()),
                "ones": int((pd.to_numeric(sdh[col], errors="coerce") == 1).sum()),
                "zeros": int((pd.to_numeric(sdh[col], errors="coerce") == 0).sum()),
            })
    pd.DataFrame(rows).to_csv(OUT / "sdh_feature_coverage.csv", index=False)

    unavailable = pd.DataFrame([
        {"feature": k, "reason": v} for k, v in UNAVAILABLE_SDH.items()
    ])
    unavailable.to_csv(OUT / "sdh_unavailable_features.csv", index=False)

    raw_cols = set(pd.read_csv(OUT / "clinical_features_raw.csv", nrows=0).columns)
    calc = pd.DataFrame([
        {"feature": c, "present_in_clinical_features_raw": c in raw_cols}
        for c in DOC_CALCULATED_COLUMNS
    ])
    calc.to_csv(OUT / "supplemental_calculated_indicator_check.csv", index=False)


def run() -> None:
    print("[Step 2f] building SDH features from PDF definitions")
    sdh = build_sdh_features()
    print(f"[Step 2f] SDH table: {sdh.shape}")

    for name, (br, bc, ar, ac) in update_ukb_all(sdh):
        print(f"[Step 2f] updated ukb_all/{name}: {br:,}x{bc} -> {ar:,}x{ac}")

    for name, (br, bc, ar, ac) in update_clean(sdh):
        print(f"[Step 2f] updated clean/{name}: {br:,}x{bc} -> {ar:,}x{ac}")

    write_reports(sdh)
    print("[Step 2f] wrote ukb_all/sdh_feature_coverage.csv")
    print("[Step 2f] wrote ukb_all/sdh_unavailable_features.csv")
    print("[Step 2f] wrote ukb_all/supplemental_calculated_indicator_check.csv")


if __name__ == "__main__":
    run()
