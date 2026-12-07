"""
Step 2e: supplement still-missing doctor-selected features.

Adds to ukb_all/ and the two clean CSVs:

  Disease event dates (→ event_outcomes_by_eid.csv):
    HBP_Date   : earliest I10-I15 first-occurrence date
    DM_Date    : earliest E10-E14 first-occurrence date
    Lipid_Date : E78 first-occurrence date
    HBP, DM, History_Lipid : binary labels (1 = event occurred)
    years_to_HBP_from_baseline, years_to_DM_from_baseline

  Social / demographic features (→ lifestyle_social.csv + clinical_features_raw.csv):
    social_support_raw   : 1 = able to confide (p2020_i0 = "Yes"), 0 = not able
    heart_rate           : from community cohort xlsx (~5 000 eids); NaN otherwise
    household_income_flag: 1 if annual income ≥ £52k
    education_flag       : 1 if "College or University degree" in qualifications
    ethnic_black         : 1 if ethnic background is Black/African/Caribbean

  NOT derivable from available raw CSV files (left as NaN):
    Psychological_flag, Social_activity, Emotional_distress,
    Income_quality, Education_quality, Healthcare, Accommodation_stability,
    Housing_quality, Local_crime_rate, Natural_environment,
    Living_alone_with_partners, family_history_cvd

  After these additions the two clean CSVs are re-supplemented and imputed.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Allow import of helpers from step2d
sys.path.insert(0, str(Path(__file__).parent))
from step2d_build_ukb_all_features import (
    ROOT, BASE, DISEASE, CLEAN, OUT,
    TARGET_CLEAN_FILES,
    read_csv_any, normalize_eid, add_derived, xlsx_first_sheet,
    vectorized_label_stratified_impute, write_atomic,
)
from step2b_expand_cohort import years_relative_to_baseline

# ─────────────────────────────────────────────────────────────────────────────
# I0-9 field codes → disease names (from first occurrences file header row)
#   p131286 = I10  essential hypertension
#   p131288 = I11  hypertensive heart disease
#   p131290 = I12  hypertensive renal disease
#   p131292 = I13  hypertensive heart-and-renal disease
#   p131294 = I15  secondary hypertension
HBP_FIELDS = ["p131286", "p131288", "p131290", "p131292", "p131294"]

# E0-9 field codes
#   p130706 = E10  Type 1 DM
#   p130708 = E11  Type 2 DM
#   p130710 = E12  malnutrition-related DM
#   p130712 = E13  other specified DM
#   p130714 = E14  unspecified DM
DM_FIELDS = ["p130706", "p130708", "p130710", "p130712", "p130714"]

#   p130808 = E78  disorders of lipoprotein metabolism (hyperlipidemia)
LIPID_FIELD = "p130808"


# ─────────────────────────────────────────────────────────────────────────────
def _load_first_occ(path: Path, keep_fields: list[str]) -> pd.DataFrame:
    """Read a first-occurrences CSV, skip the Chinese-label header row."""
    df = read_csv_any(path)
    # Row 0 has disease names instead of real eids; drop it
    df = df[pd.to_numeric(df["eid"], errors="coerce").notna()].copy()
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    for c in keep_fields:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df[["eid"] + [c for c in keep_fields if c in df.columns]]


def build_disease_dates() -> pd.DataFrame:
    """Return per-eid disease dates and binary labels for HBP, DM, Lipid."""
    fo_dir = DISEASE / "first occurrences"

    # Hypertension
    i_path = fo_dir / "I0-9_循环系统.csv"
    i_df = _load_first_occ(i_path, HBP_FIELDS)
    avail_hbp = [c for c in HBP_FIELDS if c in i_df.columns]
    if avail_hbp:
        i_df["HBP_Date"] = i_df[avail_hbp].min(axis=1)
    else:
        i_df["HBP_Date"] = pd.NaT
    hbp = i_df[["eid", "HBP_Date"]]

    # Diabetes + Hyperlipidemia
    e_path = fo_dir / "E0-9_内分泌、营养和代谢疾病.csv"
    e_df = _load_first_occ(e_path, DM_FIELDS + [LIPID_FIELD])
    avail_dm = [c for c in DM_FIELDS if c in e_df.columns]
    if avail_dm:
        e_df["DM_Date"] = e_df[avail_dm].min(axis=1)
    else:
        e_df["DM_Date"] = pd.NaT
    if LIPID_FIELD in e_df.columns:
        e_df["Lipid_Date"] = pd.to_datetime(e_df[LIPID_FIELD], errors="coerce")
    else:
        e_df["Lipid_Date"] = pd.NaT
    dm_lip = e_df[["eid", "DM_Date", "Lipid_Date"]]

    out = hbp.merge(dm_lip, on="eid", how="outer")
    out["HBP"] = out["HBP_Date"].notna().astype("Int8")
    out["DM"] = out["DM_Date"].notna().astype("Int8")
    out["History_Lipid"] = out["Lipid_Date"].notna().astype("Int8")
    return out


def build_social_features() -> pd.DataFrame:
    """Return per-eid social/demographic derived features."""
    # ── social support from loneliness file (p2020_i0 = ability to confide) ──
    lon = read_csv_any(BASE / "孤独_participant.csv")
    lon = normalize_eid(lon)
    lon["social_support_raw"] = (
        lon["p2020_i0"].astype(str).str.strip().str.lower()
        .map({"yes": 1, "no": 0})
    )
    soc = lon[["eid", "social_support_raw"]]

    # ── demographic flags from baseline ──
    demo = read_csv_any(BASE / "基线变量.csv")
    demo = normalize_eid(demo)

    income_col = "income11823135241005"
    HIGH_INCOME_VALS = {"52,000 to 100,000", "Greater than 100,000"}
    demo["household_income_flag"] = demo[income_col].astype(str).apply(
        lambda v: 1 if v in HIGH_INCOME_VALS else (0 if v not in {"nan", "Prefer not to answer", "Do not know"} else np.nan)
    )

    edu_col = "Qualifications | Instance 0"
    demo["education_flag"] = demo[edu_col].astype(str).apply(
        lambda v: 1 if "college or university degree" in v.lower() else (
            0 if v not in {"nan", "Prefer not to answer"} else np.nan
        )
    )

    eth_col = "Ethnic background | Instance 0"
    BLACK_VALS = {"caribbean", "african", "any other black background", "black or black british"}
    demo["ethnic_black"] = demo[eth_col].astype(str).str.lower().apply(
        lambda v: 1 if any(b in v for b in BLACK_VALS) else (
            0 if v not in {"nan", "prefer not to answer", "do not know"} else np.nan
        )
    )

    flags = demo[["eid", "household_income_flag", "education_flag", "ethnic_black"]]
    out = soc.merge(flags, on="eid", how="outer")

    # ── social activity + living alone from 社会隔离 xlsx ──
    # p6160_i0: group leisure activities; "None of the above" → social_activity=1 (inactive)
    # p709_i0 : household size; 1 = lives alone → living_alone=1
    # p1031_i0: friend/family visit frequency (continuous ordinal, kept as-is)
    iso_path = BASE / "社会隔离_participant.csv"
    try:
        iso = xlsx_first_sheet(iso_path)
        iso = normalize_eid(iso)
        iso["social_activity"] = iso["p6160_i0"].astype(str).str.strip().apply(
            lambda v: 1 if v.lower() in {"none of the above", "nan", "prefer not to answer"} else 0
        )
        iso["living_alone"] = pd.to_numeric(iso["p709_i0"], errors="coerce").apply(
            lambda v: 1 if v == 1 else (0 if pd.notna(v) else np.nan)
        )
        # Map p1031 visit frequency to ordinal score (1=almost daily … 6=never)
        freq_map = {
            "almost daily": 1, "2-4 times a week": 2, "about once a week": 3,
            "about once a month": 4, "once every few months": 5,
            "never or almost never": 6, "no friends/family outside household": 6,
        }
        iso["social_visit_freq"] = iso["p1031_i0"].astype(str).str.strip().str.lower().map(freq_map)
        iso_cols = normalize_eid(iso[["eid", "social_activity", "living_alone", "social_visit_freq"]])
        out = out.merge(iso_cols, on="eid", how="outer")
        print(f"[2e]   social_activity=1: {(iso['social_activity']==1).sum():,} | living_alone=1: {(iso['living_alone']==1).sum():,}")
    except Exception as exc:
        print(f"[2e] WARNING: could not load 社会隔离 xlsx: {exc}")

    # ── natural environment percentage from 居家环境噪音.csv ──
    env_path = BASE / "居家环境噪音.csv"
    if env_path.exists():
        env = read_csv_any(env_path).rename(columns={
            "Participant ID": "eid",
            "Natural environment percentage, buffer 1000m | Instance 0": "natural_env_pct_1km",
            "Natural environment percentage, buffer 300m | Instance 0": "natural_env_pct_300m",
            "Living environment score (England)": "living_env_score",
        })
        env = normalize_eid(env[["eid", "natural_env_pct_1km", "natural_env_pct_300m", "living_env_score"]])
        out = out.merge(env, on="eid", how="outer")
        print(f"[2e]   natural_env_pct_1km: {env['natural_env_pct_1km'].notna().sum():,} non-null")

    # ── heart rate from community cohort xlsx (sparse: ~5 000 eids) ──
    comm_path = ROOT / "ukb_clinical_row" / "ukb-社区" / (
        "副本community.clinicaldata原始数据 - 删除年龄大于85岁（基线统计数据5038）.xlsx"
    )
    if comm_path.exists():
        try:
            comm = xlsx_first_sheet(comm_path, usecols=["eid", "heart rate"])
            comm = normalize_eid(comm).rename(columns={"heart rate": "heart_rate"})
            out = out.merge(comm, on="eid", how="outer")
        except Exception as exc:
            print(f"[2e] WARNING: could not load community xlsx: {exc}")
    else:
        print("[2e] community xlsx not found; heart_rate will be NaN")

    return out


# ─────────────────────────────────────────────────────────────────────────────
def update_event_outcomes(disease_dates: pd.DataFrame) -> None:
    path = OUT / "event_outcomes_by_eid.csv"
    ev = read_csv_any(path)

    # Avoid double-adding columns
    new_cols = ["HBP_Date", "DM_Date", "Lipid_Date", "HBP", "DM", "History_Lipid",
                "years_to_HBP_from_baseline", "years_to_DM_from_baseline"]
    ev = ev.drop(columns=[c for c in new_cols if c in ev.columns])

    ev["eid"] = pd.to_numeric(ev["eid"], errors="coerce").astype("Int64")
    ev = ev.merge(disease_dates, on="eid", how="left")

    # Derive years-to-event from baseline
    baseline = pd.to_datetime(ev.get("UKB_Assessment_Date"), errors="coerce")
    ev["years_to_HBP_from_baseline"] = years_relative_to_baseline(
        pd.to_datetime(ev["HBP_Date"], errors="coerce"), baseline
    )
    ev["years_to_DM_from_baseline"] = years_relative_to_baseline(
        pd.to_datetime(ev["DM_Date"], errors="coerce"), baseline
    )

    write_atomic(ev, path)
    print(f"[2e] updated event_outcomes_by_eid.csv: {ev.shape}")


def update_lifestyle_social(social: pd.DataFrame) -> None:
    path = OUT / "lifestyle_social.csv"
    ls = read_csv_any(path)

    new_cols = ["social_support_raw", "household_income_flag", "education_flag", "ethnic_black",
                "heart_rate", "social_activity", "living_alone", "social_visit_freq",
                "natural_env_pct_1km", "natural_env_pct_300m", "living_env_score"]
    ls = ls.drop(columns=[c for c in new_cols if c in ls.columns])

    ls["eid"] = pd.to_numeric(ls["eid"], errors="coerce").astype("Int64")
    ls = ls.merge(social, on="eid", how="outer")

    write_atomic(ls, path)
    print(f"[2e] updated lifestyle_social.csv: {ls.shape}")


def update_clinical_features_raw(social: pd.DataFrame, disease_dates: pd.DataFrame) -> None:
    """Merge social features and disease labels into the wide clinical_features_raw table."""
    path = OUT / "clinical_features_raw.csv"
    raw = read_csv_any(path)

    new_cols = ["social_support_raw", "household_income_flag", "education_flag", "ethnic_black",
                "heart_rate", "social_activity", "living_alone", "social_visit_freq",
                "natural_env_pct_1km", "natural_env_pct_300m", "living_env_score",
                "HBP_Date", "DM_Date", "Lipid_Date", "HBP", "DM", "History_Lipid"]
    raw = raw.drop(columns=[c for c in new_cols if c in raw.columns])

    raw["eid"] = pd.to_numeric(raw["eid"], errors="coerce").astype("Int64")
    raw = raw.merge(social, on="eid", how="left")
    raw = raw.merge(disease_dates, on="eid", how="left")
    raw = add_derived(raw)

    write_atomic(raw, path)
    print(f"[2e] updated clinical_features_raw.csv: {raw.shape}")

    # Re-generate imputed version
    ev = read_csv_any(OUT / "event_outcomes_by_eid.csv")
    ev["eid"] = pd.to_numeric(ev["eid"], errors="coerce").astype("Int64")
    label_df = ev[["eid", "AF", "IHD"]].dropna(subset=["eid"])
    merged = raw.merge(label_df, on="eid", how="left")
    merged[["AF", "IHD"]] = merged[["AF", "IHD"]].fillna(0).astype(int)
    label_cols = [c for c in ["AF", "IHD", "HBP", "DM", "History_Lipid"] if c in merged.columns]
    protected = {"eid", "ukb_assessment_date", "UKB_Assessment_Date"}
    date_cols = {c for c in merged.columns if "Date" in c or "date" in c}
    feature_cols = [c for c in merged.columns if c not in protected and c not in label_cols and c not in date_cols]
    int_cols = [c for c in feature_cols
                if c in {"sex", "drinking", "smoking", "usual_walking_pace"}]
    merged = vectorized_label_stratified_impute(merged, label_cols, feature_cols, int_cols)
    imputed = merged.drop(columns=["AF", "IHD"])
    write_atomic(imputed, OUT / "clinical_features_imputed.csv")
    print(f"[2e] updated clinical_features_imputed.csv: {imputed.shape}")


def supplement_clean_files(social: pd.DataFrame, disease_dates: pd.DataFrame) -> None:
    """Merge new social features + disease dates into both clean cohort CSVs."""
    new_feature_cols = ["social_support_raw", "household_income_flag", "education_flag",
                        "ethnic_black", "heart_rate", "social_activity", "living_alone",
                        "social_visit_freq", "natural_env_pct_1km", "natural_env_pct_300m",
                        "living_env_score"]
    new_label_cols = ["HBP_Date", "DM_Date", "Lipid_Date",
                      "HBP", "DM", "History_Lipid",
                      "years_to_HBP_from_baseline", "years_to_DM_from_baseline"]

    for path in TARGET_CLEAN_FILES:
        df = read_csv_any(path)
        df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")

        # Merge social features
        drop_feat = [c for c in new_feature_cols if c in df.columns]
        df = df.drop(columns=drop_feat).merge(social, on="eid", how="left")

        # Merge disease dates/labels
        drop_ev = [c for c in new_label_cols if c in df.columns]
        df = df.drop(columns=drop_ev).merge(disease_dates, on="eid", how="left")

        # Re-derive computed features that depend on updated fields
        df = add_derived(df)

        # Impute numeric clinical features
        label_cols = [c for c in ["High_Blood_Pressure", "Diabetes", "IHD", "AF", "HBP", "DM"] if c in df.columns]
        protected = {"eid", "ECG_Date", "UKB_Assessment_Date",
                     "HBP_Date", "DM_Date", "Lipid_Date",
                     "years_to_IHD", "years_to_AF",
                     "years_to_HBP_from_baseline", "years_to_DM_from_baseline"}
        date_cols = {c for c in df.columns if "Date" in c or "date" in c}
        feat_cols = [c for c in df.columns
                     if c not in protected and c not in label_cols and c not in date_cols]
        int_cols = [c for c in feat_cols
                    if c in {"sex", "drinking", "smoking", "usual_walking_pace",
                             "household_income_flag", "education_flag", "ethnic_black",
                             "social_support_raw", "social_activity", "living_alone",
                             "HBP", "DM", "History_Lipid"}]
        df = vectorized_label_stratified_impute(df, label_cols, feat_cols, int_cols)

        write_atomic(df, path)
        print(f"[2e] updated {path.name}: {df.shape}")


# ─────────────────────────────────────────────────────────────────────────────
def run() -> None:
    print("[2e] building disease dates …")
    disease_dates = build_disease_dates()
    print(f"  HBP: {disease_dates['HBP'].sum()} events  "
          f"DM: {disease_dates['DM'].sum()}  "
          f"Lipid: {disease_dates['History_Lipid'].sum()}")

    print("[2e] building social features …")
    social = build_social_features()
    print(f"  social_support_raw: {social['social_support_raw'].notna().sum()} non-null")
    if "heart_rate" in social.columns:
        print(f"  heart_rate: {social['heart_rate'].notna().sum()} non-null")

    update_event_outcomes(disease_dates)
    update_lifestyle_social(social)
    update_clinical_features_raw(social, disease_dates)
    supplement_clean_files(social, disease_dates)
    print("[2e] done.")


if __name__ == "__main__":
    run()
