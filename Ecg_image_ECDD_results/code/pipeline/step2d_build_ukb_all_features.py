"""
Step 2d: build UKB-wide clinical feature tables and supplement cleaned cohorts.

This step uses the doctor-selected feature set in `ukb_clinical_row/4000_final.xlsx`
as the target feature specification, then rebuilds the features from full UKB
source tables where possible. Outputs are written to `ukb_all/`.

It also supplements:
  - ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv
  - ukb_clincial_data_clean/ukb_full_disease_cohort.csv

Missing clinical feature values in the cleaned cohort files are imputed using the
same label-stratified mean/mode strategy used in Step 2/2b. Event dates are not
imputed.
"""
from __future__ import annotations

import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from step2b_expand_cohort import years_relative_to_baseline


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ukb_clinical_row" / "ukb_基线变量整理"
DISEASE = ROOT / "ukb_clinical_row" / "ukb_疾病事件整理"
CLEAN = ROOT / "ukb_clincial_data_clean"
OUT = ROOT / "ukb_all"

TARGET_CLEAN_FILES = [
    CLEAN / "ukb_ecg_clinical_labels.csv",
    CLEAN / "ukb_full_disease_cohort.csv",
]


def read_csv_any(path: Path, **kwargs) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
        except Exception:
            continue
    return pd.read_csv(path, low_memory=False, **kwargs)


def xlsx_first_sheet(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Read first worksheet from xlsx with stdlib only."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    def col_index(ref: str) -> int:
        letters = "".join(ch for ch in ref if ch.isalpha())
        idx = 0
        for ch in letters:
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        return idx - 1

    with ZipFile(path) as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as fh:
                for _, elem in ET.iterparse(fh, events=("end",)):
                    if elem.tag == ns + "si":
                        shared.append("".join(t.text or "" for t in elem.iter(ns + "t")))
                        elem.clear()

        rows = []
        headers = None
        selected = None
        with zf.open("xl/worksheets/sheet1.xml") as fh:
            for _, elem in ET.iterparse(fh, events=("end",)):
                if elem.tag != ns + "row":
                    continue
                cells = {}
                for cell in elem.findall(ns + "c"):
                    ref = cell.attrib.get("r", "")
                    v = cell.find(ns + "v")
                    if v is None:
                        continue
                    value = v.text
                    if cell.attrib.get("t") == "s" and value not in (None, ""):
                        value = shared[int(value)]
                    cells[col_index(ref)] = value

                if elem.attrib.get("r") == "1":
                    max_col = max(cells) if cells else -1
                    headers = [cells.get(i, "") for i in range(max_col + 1)]
                    selected = [
                        i for i, h in enumerate(headers)
                        if usecols is None or h in usecols
                    ]
                elif headers is not None:
                    rows.append({headers[i]: cells.get(i, np.nan) for i in selected})
                elem.clear()

    return pd.DataFrame(rows)


def normalize_eid(df: pd.DataFrame, col: str = "eid") -> pd.DataFrame:
    df = df.copy()
    df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df.dropna(subset=[col]).drop_duplicates(subset=[col], keep="first")


def to_num(df: pd.DataFrame, except_cols: set[str] | None = None) -> pd.DataFrame:
    except_cols = except_cols or set()
    for col in df.columns:
        if col not in except_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def safe_div(a, b):
    b = b.where(b > 0)
    return a / b


def safe_ln(x):
    return np.log(x.where(x > 0))


def safe_log10(x):
    return np.log10(x.where(x > 0))


def build_demographic() -> pd.DataFrame:
    b = read_csv_any(BASE / "基线变量.csv")
    b = b.rename(columns={
        "Sex": "sex",
        "Age at recruitment": "age",
        "Year of birth": "year_of_birth",
        "Month of birth": "month_of_birth",
        "Qualifications | Instance 0": "education_qualifications",
        "income11823135241005": "household_income_raw",
        "Townsend deprivation index at recruitment": "townsend_deprivation_index",
        "DBP": "dbp",
        "SBP": "sbp",
        "Job involves shift work | Instance 0": "shift_work",
        "Date of attending assessment centre | Instance 0": "ukb_assessment_date",
        "Body mass index (BMI)": "bmi_baseline",
        "UK Biobank assessment centre | Instance 0": "assessment_centre",
        "Ethnic background | Instance 0": "ethnic_background",
        "MET hour all": "met_hour_all_baseline",
        "AlcoholON2C": "drinking",
        "SmokingON2C": "smoking",
    })
    keep = [
        "eid", "sex", "age", "year_of_birth", "month_of_birth",
        "education_qualifications", "household_income_raw",
        "townsend_deprivation_index", "dbp", "sbp", "shift_work",
        "ukb_assessment_date", "bmi_baseline", "assessment_centre",
        "ethnic_background", "met_hour_all_baseline", "drinking", "smoking",
    ]
    b["sex"] = b["sex"].map({"Female": 0, "Male": 1}).combine_first(pd.to_numeric(b["sex"], errors="coerce"))
    return normalize_eid(b[keep])


def build_anthropometric() -> pd.DataFrame:
    body = read_csv_any(BASE / "身材汇总.csv")
    body = body.rename(columns={
        "Participant ID": "eid",
        "Body mass index (BMI) | Instance 0(participant - p21001_i0)": "bmi_body_summary",
        "Standing height | Instance 0": "height_cm",
        "Weight | Instance 0": "weight_kg",
        "Waist circumference | Instance 0": "waistline",
        "Hip circumference | Instance 0": "hip_circumference",
        "Seated height | Instance 0": "seated_height",
        "Sitting height | Instance 0": "sitting_height",
    })
    keep = ["eid", "bmi_body_summary", "height_cm", "weight_kg", "waistline",
            "hip_circumference", "seated_height", "sitting_height"]
    return normalize_eid(body[keep])


def build_blood_count() -> pd.DataFrame:
    bc = read_csv_any(BASE / "血常规_participant.csv")
    bc = bc.rename(columns={
        "Participant ID": "eid",
        "Haemoglobin concentration | Instance 0": "hb",
        "Lymphocyte count | Instance 0": "lymphocyte_count",
        "Mean corpuscular volume | Instance 0": "mean_corpuscular_volume",
        "Mean platelet (thrombocyte) volume | Instance 0": "mean_platelet_volume",
        "Monocyte count | Instance 0": "monocyte_count",
        "Neutrophill count | Instance 0": "neutrophil_count",
        "Platelet count | Instance 0": "plateletcount",
        "Platelet crit | Instance 0": "platelet_crit",
        "Platelet distribution width | Instance 0": "platelet_distribution_width",
        "Red blood cell (erythrocyte) count | Instance 0": "rbc_count",
        "Red blood cell (erythrocyte) distribution width | Instance 0": "rbc_distribution_width",
        "White blood cell (leukocyte) count | Instance 0": "leukocyte",
    })
    keep = ["eid", "hb", "lymphocyte_count", "mean_corpuscular_volume",
            "mean_platelet_volume", "monocyte_count", "neutrophil_count",
            "plateletcount", "platelet_crit", "platelet_distribution_width",
            "rbc_count", "rbc_distribution_width", "leukocyte"]
    return normalize_eid(bc[keep])


def build_biochemistry() -> pd.DataFrame:
    bio = read_csv_any(BASE / "血液生化_participant.csv")
    bio = bio.rename(columns={
        "Participant ID": "eid",
        "Alanine aminotransferase | Instance 0": "alanine_aminotransferase",
        "Albumin | Instance 0": "albumin",
        "Alkaline phosphatase | Instance 0": "alkaline_phosphatase",
        "Apolipoprotein A | Instance 0": "apolipoprotein_a",
        "Apolipoprotein B | Instance 0": "apolipoprotein_b",
        "Aspartate aminotransferase | Instance 0": "ast",
        "C-reactive protein | Instance 0": "crp",
        "Calcium | Instance 0": "calcium",
        "Cholesterol | Instance 0": "totalcholesterol",
        "Creatinine | Instance 0": "creatinine",
        "Cystatin C | Instance 0": "cystatin_c",
        "Direct bilirubin | Instance 0": "conjugatedbilirubin",
        "Gamma glutamyltransferase | Instance 0": "gamma_glutamyltransferase",
        "Glucose | Instance 0": "glu",
        "Glycated haemoglobin (HbA1c) | Instance 0": "hba1c_mmol_mol",
        "HDL cholesterol | Instance 0": "hdl",
        "IGF-1 | Instance 0": "igf_1",
        "LDL direct | Instance 0": "ldl",
        "Lipoprotein A | Instance 0": "lipoprotein_a",
        "Oestradiol | Instance 0": "oestradiol",
        "Phosphate | Instance 0": "phosphate",
        "Rheumatoid factor | Instance 0": "rheumatoid_factor",
        "SHBG | Instance 0": "shbg",
        "Testosterone | Instance 0": "testosterone",
        "Total bilirubin | Instance 0": "totalbilirubin",
        "Total protein | Instance 0": "total_protein",
        "Triglycerides | Instance 0": "triglycerides",
        "Urate | Instance 0": "urate",
        "Urea | Instance 0": "bloodurea",
        "Vitamin D | Instance 0": "vitamin_d",
        "TYG": "tyg",
    })
    bio = normalize_eid(bio)
    bio["glu_mgdl"] = pd.to_numeric(bio["glu"], errors="coerce") * 18.0
    bio["tg_mgdl"] = pd.to_numeric(bio["triglycerides"], errors="coerce") * 88.5
    bio["ldl_mgdl"] = pd.to_numeric(bio["ldl"], errors="coerce") * 38.6
    bio["hdl_mgdl"] = pd.to_numeric(bio["hdl"], errors="coerce") * 38.6
    bio["totalcholesterol_mgdl"] = pd.to_numeric(bio["totalcholesterol"], errors="coerce") * 38.6
    hba1c_percent = 0.09148 * pd.to_numeric(bio["hba1c_mmol_mol"], errors="coerce") + 2.152
    # Estimated average glucose from HbA1c percent, retained for compatibility
    # with the doctor-selected field named HbA1c_mgdl in 4000_final.xlsx.
    bio["hba1c_mgdl"] = 28.7 * hba1c_percent - 46.7
    return bio


def build_nutrition_sarcopenia() -> pd.DataFrame:
    nut = read_csv_any(BASE / "PNI+CONUT+GNRI.csv")
    nut = nut.rename(columns={"PNI": "pni", "CONUT": "conut", "GNRI": "gnri"})
    nut = nut[["eid", "pni", "conut", "gnri"]]
    sarc = xlsx_first_sheet(BASE / "肌少症_participant.xlsx", usecols=[
        "eid", "p46_i0 Hand grip strength (left) ",
        "p47_i0 Hand grip strength (right)",
        "p924_i0 Usual walking pace", "ALM", "ALM2",
    ])
    sarc = sarc.rename(columns={
        "p46_i0 Hand grip strength (left) ": "hand_grip_left_kg",
        "p47_i0 Hand grip strength (right)": "hand_grip_right_kg",
        "p924_i0 Usual walking pace": "usual_walking_pace",
        "ALM": "alm",
        "ALM2": "alm_height2",
    })
    sarc["usual_walking_pace"] = sarc["usual_walking_pace"].map({
        "Slow pace": 1, "Steady average pace": 2, "Brisk pace": 3,
        "None of the above": np.nan, "Prefer not to answer": np.nan, "NA": np.nan,
    }).combine_first(pd.to_numeric(sarc["usual_walking_pace"], errors="coerce"))
    out = normalize_eid(nut).merge(normalize_eid(sarc), on="eid", how="outer")
    return out


def build_lifestyle_social() -> pd.DataFrame:
    demo = build_demographic()[["eid", "household_income_raw", "education_qualifications", "ethnic_background"]]
    sleep = read_csv_any(BASE / "睡眠_participant.csv").rename(columns={
        "id": "eid",
        "Sleep duration | Instance 0": "sleep_duration_hours",
        "睡眠总分": "sleep_score",
    })
    sleep = sleep[["eid", "sleep_duration_hours", "sleep_score"]]
    activity = read_csv_any(BASE / "运动数据.csv").rename(columns={
        "Participant ID": "eid",
        "MET minutes per week for moderate activity | Instance 0": "met_mod_min_week",
        "MET minutes per week for vigorous activity | Instance 0": "met_vig_min_week",
        "MET minutes per week for walking | Instance 0": "met_walk_min_week",
        "MET hour all": "met_hour_all",
        "Summed days activity | Instance 0": "summed_days_activity",
        "Summed minutes activity | Instance 0": "summed_minutes_activity",
    })
    activity = activity[["eid", "met_mod_min_week", "met_vig_min_week", "met_walk_min_week",
                         "met_hour_all", "summed_days_activity", "summed_minutes_activity"]]
    diet = read_csv_any(BASE / "饮食-触碰.csv").rename(columns={"Participant ID": "eid"})
    diet_cols = [c for c in diet.columns if c != "eid" and not str(c).startswith("Unnamed")]
    diet["diet_feature_count"] = diet[diet_cols].notna().sum(axis=1)
    diet = diet[["eid", "diet_feature_count"] + diet_cols[:12]]
    lonely = read_csv_any(BASE / "孤独_participant.csv")[["eid", "孤独"]].rename(columns={"孤独": "loneliness"})
    social_path = BASE / "社会隔离_participant.csv"
    if social_path.read_bytes()[:2] == b"PK":
        social = xlsx_first_sheet(social_path)
    else:
        social = read_csv_any(social_path)
    social = social.rename(columns={"社会隔离": "social_isolation"})
    if "eid" not in social.columns and "Participant ID" in social.columns:
        social = social.rename(columns={"Participant ID": "eid"})
    social_cols = [c for c in ["eid", "social_isolation"] if c in social.columns]
    social = social[social_cols] if len(social_cols) > 1 else pd.DataFrame(columns=["eid", "social_isolation"])
    work = read_csv_any(BASE / "工作状态_participant.csv")
    work = work.rename(columns={"p20119_i0": "employment_status", "p826_i0": "shift_work_raw"})
    work = work[[c for c in ["eid", "employment_status", "shift_work_raw"] if c in work.columns]]
    out = normalize_eid(demo)
    for part in [sleep, activity, diet, lonely, social, work]:
        if "eid" in part.columns:
            out = out.merge(normalize_eid(part), on="eid", how="outer")
    return out


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c not in {"eid", "ukb_assessment_date"}:
            df[c] = pd.to_numeric(df[c], errors="ignore")
    def num_col(name: str) -> pd.Series:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
        return pd.Series(np.nan, index=df.index)

    sex = num_col("sex")
    age = num_col("age")
    weight = num_col("weight_kg")
    height = num_col("height_cm")
    bmi = num_col("bmi").combine_first(num_col("bmi_baseline"))
    waist = num_col("waistline")
    platelet = num_col("plateletcount")
    neut = num_col("neutrophil_count")
    lymph = num_col("lymphocyte_count")
    tg = num_col("triglycerides")
    hdl = num_col("hdl")
    ldl = num_col("ldl")
    tc = num_col("totalcholesterol")
    glu = num_col("glu")
    hba1c = num_col("hba1c_mmol_mol")
    hbp = (
        num_col("High_Blood_Pressure")
        .combine_first(num_col("history_hbp"))
        .combine_first(num_col("HBP"))
    )
    df["hba1c_percent"] = 0.09148 * hba1c + 2.152
    df["glu_mgdl"] = glu * 18.0
    df["tg_mgdl"] = tg * 88.5
    df["ldl_mgdl"] = ldl * 38.6
    df["hdl_mgdl"] = hdl * 38.6
    df["totalcholesterol_mgdl"] = tc * 38.6
    df["hba1c_mgdl"] = 28.7 * df["hba1c_percent"] - 46.7
    df["bmi"] = num_col("bmi_body_summary").combine_first(bmi)
    df["bmr_mifflin"] = np.nan
    male = sex == 1
    female = sex == 0
    df.loc[male, "bmr_mifflin"] = 10 * weight[male] + 6.25 * height[male] - 5 * age[male] + 5
    df.loc[female, "bmr_mifflin"] = 10 * weight[female] + 6.25 * height[female] - 5 * age[female] - 161
    df["sii"] = safe_div(platelet * neut, lymph)
    df["arteriosclerosis_index"] = safe_div(tc - hdl, hdl)
    df["atherogenic_index_plasma"] = safe_log10(safe_div(tg, hdl))
    tg_mg = tg * 88.5
    hdl_mg = hdl * 38.6
    glu_mg = glu * 18.0
    df["mets_ir"] = safe_div(safe_ln((2 * glu_mg + tg_mg) * df["bmi"]), safe_ln(hdl_mg))
    df["ldl_hdl_ratio"] = safe_div(ldl, hdl)
    df["neutrophil_lymphocyte_ratio"] = safe_div(neut, lymph)
    df["tg_hdl_ratio_mgdl"] = safe_div(tg_mg, hdl_mg)
    df["waist_height_ratio"] = safe_div(waist, height)
    df["cardiometabolic_index"] = df["waist_height_ratio"] * df["tg_hdl_ratio_mgdl"]
    df["glucose_disposal_rate"] = 21.158 - 0.09 * waist - 3.407 * hbp - 0.551 * df["hba1c_percent"]
    df["bri"] = 364.2 - 365.5 * np.sqrt(
        1 - ((waist / (2 * np.pi)) ** 2 / ((0.5 * height) ** 2))
    )
    return df


def build_all_features() -> dict[str, pd.DataFrame]:
    parts = {
        "demographic_baseline": build_demographic(),
        "anthropometric": build_anthropometric(),
        "blood_count": build_blood_count(),
        "biochemistry": build_biochemistry(),
        "nutrition_sarcopenia": build_nutrition_sarcopenia(),
        "lifestyle_social": build_lifestyle_social(),
    }
    wide = None
    for part in parts.values():
        wide = part if wide is None else wide.merge(part, on="eid", how="outer", suffixes=("", "_dup"))
    dup_cols = [c for c in wide.columns if c.endswith("_dup")]
    wide = wide.drop(columns=dup_cols)
    wide = add_derived(wide)
    parts["clinical_features_raw"] = wide
    return parts


def build_event_tables(all_eids: pd.Series) -> dict[str, pd.DataFrame]:
    eids = pd.DataFrame({"eid": pd.to_numeric(all_eids, errors="coerce").dropna().astype("Int64").drop_duplicates()})
    circ = read_csv_any(DISEASE / "first occurrences" / "I0-9_循环系统.csv")
    circ["eid"] = pd.to_numeric(circ["eid"], errors="coerce").astype("Int64")
    circ_dates = circ.copy()
    for c in circ_dates.columns:
        if c != "eid":
            circ_dates[c] = pd.to_datetime(circ_dates[c], errors="coerce")
    out = eids.merge(circ_dates[["eid", "p53_i0", "p131350", "p131296", "p131298", "p131300", "p131302", "p131304", "p131306"]], on="eid", how="left")
    out = out.rename(columns={"p53_i0": "UKB_Assessment_Date", "p131350": "AF_Date"})
    ihd_cols = ["p131296", "p131298", "p131300", "p131302", "p131304", "p131306"]
    out["IHD_Date"] = out[ihd_cols].min(axis=1)
    ecg = read_csv_any(CLEAN / "ukb_ecg_clinical_labels.csv", usecols=["eid", "ECG_Date"])
    ecg["ECG_Date"] = pd.to_datetime(ecg["ECG_Date"], errors="coerce")
    out = out.merge(ecg, on="eid", how="left")
    death = read_csv_any(BASE / "死亡数据_death.csv")
    death["date_of_death"] = pd.to_datetime(death["date_of_death"], errors="coerce")
    death = death.groupby("eid", as_index=False)["date_of_death"].min()
    out = out.merge(death, on="eid", how="left").rename(columns={"date_of_death": "Death_Date"})
    out["AF"] = out["AF_Date"].notna().astype(int)
    out["IHD"] = out["IHD_Date"].notna().astype(int)
    out["death_observed"] = out["Death_Date"].notna().astype(int)
    out["years_to_AF_from_baseline"] = years_relative_to_baseline(out["AF_Date"], out["UKB_Assessment_Date"])
    out["years_to_IHD_from_baseline"] = years_relative_to_baseline(out["IHD_Date"], out["UKB_Assessment_Date"])
    out["years_to_AF_from_ECG"] = years_relative_to_baseline(out["AF_Date"], out["ECG_Date"])
    out["years_to_IHD_from_ECG"] = years_relative_to_baseline(out["IHD_Date"], out["ECG_Date"])

    long_rows = []
    first_dir = DISEASE / "first occurrences"
    for f in sorted(first_dir.glob("*.csv")):
        try:
            d = read_csv_any(f)
        except Exception:
            continue
        if "eid" not in d.columns:
            continue
        for col in d.columns:
            if col == "eid":
                continue
            vals = pd.to_datetime(d[col], errors="coerce")
            mask = vals.notna()
            if mask.any():
                tmp = pd.DataFrame({
                    "eid": pd.to_numeric(d.loc[mask, "eid"], errors="coerce").astype("Int64"),
                    "event_source_file": f.name,
                    "event_field": col,
                    "event_date": vals[mask].dt.strftime("%Y-%m-%d"),
                })
                long_rows.append(tmp)
    long = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame(columns=["eid", "event_source_file", "event_field", "event_date"])
    return {"event_outcomes_by_eid": out, "first_occurrences_long": long}


def impute_features(df: pd.DataFrame, label_df: pd.DataFrame) -> pd.DataFrame:
    merged = df.merge(label_df[["eid", "AF", "IHD"]], on="eid", how="left")
    merged[["AF", "IHD"]] = merged[["AF", "IHD"]].fillna(0).astype(int)
    feature_cols = [c for c in merged.columns if c not in {"eid", "AF", "IHD", "ukb_assessment_date"}]
    int_cols = [
        c for c in feature_cols
        if c in {"sex", "drinking", "smoking", "usual_walking_pace", "High_Blood_Pressure", "Diabetes", "IHD", "AF"}
    ]
    merged = vectorized_label_stratified_impute(merged, ["AF", "IHD"], feature_cols, int_cols)
    return merged.drop(columns=["AF", "IHD"])


def vectorized_label_stratified_impute(df: pd.DataFrame, label_cols: list[str],
                                       feat_cols: list[str], int_cols: list[str]) -> pd.DataFrame:
    """Vectorized version of the Step 2 label-stratified mean imputation."""
    df = df.copy()
    feat_cols = [c for c in feat_cols if c in df.columns]
    if not feat_cols:
        return df
    numeric_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feat_cols if c not in numeric_cols]
    global_mean = df[numeric_cols].mean(numeric_only=True) if numeric_cols else pd.Series(dtype=float)
    global_mode = {
        c: (df[c].mode(dropna=True).iloc[0] if not df[c].mode(dropna=True).empty else np.nan)
        for c in categorical_cols
    }
    label_means = {
        lbl: df.loc[df[lbl].fillna(0).astype(int) == 1, numeric_cols].mean(numeric_only=True)
        for lbl in label_cols if lbl in df.columns
    }
    label_modes = {}
    for lbl in label_cols:
        if lbl not in df.columns:
            continue
        sub = df.loc[df[lbl].fillna(0).astype(int) == 1, categorical_cols]
        label_modes[lbl] = {
            c: (sub[c].mode(dropna=True).iloc[0] if not sub[c].mode(dropna=True).empty else global_mode.get(c, np.nan))
            for c in categorical_cols
        }

    active = pd.Series("", index=df.index, dtype=object)
    for lbl in label_cols:
        if lbl in df.columns:
            active += np.where(df[lbl].fillna(0).astype(int) == 1, lbl + "|", "")

    for key in active.unique():
        idx = active == key
        if key:
            labels = [x for x in key.split("|") if x]
            ref = pd.concat([label_means[x] for x in labels], axis=1).mean(axis=1) if numeric_cols else pd.Series(dtype=float)
            cat_ref = {
                c: next((label_modes[x].get(c) for x in labels if pd.notna(label_modes[x].get(c))), global_mode.get(c, np.nan))
                for c in categorical_cols
            }
        else:
            ref = global_mean
            cat_ref = global_mode
        if numeric_cols:
            block = df.loc[idx, numeric_cols]
            df.loc[idx, numeric_cols] = block.fillna(ref)
        for c in categorical_cols:
            if c in df.columns:
                df.loc[idx, c] = df.loc[idx, c].fillna(cat_ref.get(c, np.nan))

    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round()
    return df


def write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def supplement_clean_files(all_raw: pd.DataFrame, outcomes: pd.DataFrame) -> list[dict]:
    # Exclude baseline anchor from feature supplement; keep event dates separate.
    feature_cols = [c for c in all_raw.columns if c not in {"ukb_assessment_date"}]
    feature_table = all_raw[feature_cols]
    stats = []
    for path in TARGET_CLEAN_FILES:
        df = read_csv_any(path)
        before = df.shape
        # Drop columns that will be re-supplied, preserving labels/date columns.
        overlap = [c for c in feature_table.columns if c in df.columns and c != "eid"]
        df = df.drop(columns=overlap)
        df = df.merge(feature_table, on="eid", how="left")
        df = add_derived(df)
        label_cols = [c for c in ["High_Blood_Pressure", "Diabetes", "IHD", "AF"] if c in df.columns]
        protected = {"eid", "ECG_Date", "UKB_Assessment_Date", "years_to_IHD", "years_to_AF"}
        feat_cols = [
            c for c in df.columns
            if c not in protected and c not in label_cols
        ]
        int_cols = [c for c in feat_cols if c in {"sex", "drinking", "smoking", "usual_walking_pace"}]
        df = vectorized_label_stratified_impute(df, label_cols, feat_cols, int_cols)
        write_atomic(df, path)
        stats.append({"file": str(path), "before_rows": before[0], "before_cols": before[1], "after_rows": df.shape[0], "after_cols": df.shape[1]})
    return stats


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    features = build_all_features()
    all_raw = features["clinical_features_raw"]
    events = build_event_tables(all_raw["eid"])
    outcomes = events["event_outcomes_by_eid"]
    imputed = impute_features(all_raw, outcomes)

    for name, df in features.items():
        write_atomic(df, OUT / f"{name}.csv")
        print(f"[Step 2d] wrote {name}.csv: {df.shape}")
    for name, df in events.items():
        write_atomic(df, OUT / f"{name}.csv")
        print(f"[Step 2d] wrote {name}.csv: {df.shape}")
    write_atomic(imputed, OUT / "clinical_features_imputed.csv")
    print(f"[Step 2d] wrote clinical_features_imputed.csv: {imputed.shape}")

    stats = supplement_clean_files(all_raw, outcomes)
    for s in stats:
        print(f"[Step 2d] updated {Path(s['file']).name}: {s['before_rows']:,}x{s['before_cols']} -> {s['after_rows']:,}x{s['after_cols']}")


if __name__ == "__main__":
    run()
