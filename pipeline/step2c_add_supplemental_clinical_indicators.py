"""
Step 2c: add supplemental clinical indicators to cleaned UKB cohort tables.

The supplemental indicator list comes from:
  ukb_clinical_row/增补及调整指标UKB - 调整单位后.doc

Outputs updated in place:
  ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv
  ukb_clincial_data_clean/ukb_full_disease_cohort.csv
"""
from __future__ import annotations

import math
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "ukb_clincial_data_clean"
BASE_DIR = ROOT / "ukb_clinical_row" / "ukb_基线变量整理"

TARGET_FILES = [
    CLEAN_DIR / "ukb_ecg_clinical_labels.csv",
    CLEAN_DIR / "ukb_full_disease_cohort.csv",
]

BODY_CSV = BASE_DIR / "身材汇总.csv"
BLOOD_COUNT_CSV = BASE_DIR / "血常规_participant.csv"
BIOCHEM_CSV = BASE_DIR / "血液生化_participant.csv"
NUTRITION_CSV = BASE_DIR / "PNI+CONUT+GNRI.csv"
SARCOPENIA_XLSX = BASE_DIR / "肌少症_participant.xlsx"

SUPPLEMENT_COLUMNS = [
    "bmi_body_summary",
    "weight_kg",
    "height_cm",
    "lymphocyte_count",
    "neutrophil_count",
    "hba1c_mmol_mol",
    "hba1c_percent",
    "hand_grip_left_kg",
    "hand_grip_right_kg",
    "usual_walking_pace",
    "alm",
    "alm_height2",
    "pni",
    "conut",
    "gnri",
    "bmr_mifflin",
    "sii",
    "arteriosclerosis_index",
    "atherogenic_index_plasma",
    "mets_ir",
    "ldl_hdl_ratio",
    "neutrophil_lymphocyte_ratio",
    "tg_hdl_ratio_mgdl",
    "waist_height_ratio",
    "cardiometabolic_index",
    "glucose_disposal_rate",
]


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _safe_div(numerator, denominator):
    denominator = denominator.where(denominator > 0)
    return numerator / denominator


def _safe_log(value, base: str = "e"):
    value = value.where(value > 0)
    if base == "10":
        return np.log10(value)
    return np.log(value)


def read_sarcopenia_xlsx(path: Path) -> pd.DataFrame:
    """Read selected columns from an xlsx file using only the Python stdlib."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    def col_index(cell_ref: str) -> int:
        letters = "".join(ch for ch in cell_ref if ch.isalpha())
        idx = 0
        for ch in letters:
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        return idx - 1

    with ZipFile(path) as zf:
        shared_strings = []
        with zf.open("xl/sharedStrings.xml") as fh:
            for _, elem in ET.iterparse(fh, events=("end",)):
                if elem.tag == ns + "si":
                    shared_strings.append("".join(t.text or "" for t in elem.iter(ns + "t")))
                    elem.clear()

        rows = []
        headers = None
        selected = None
        wanted = {
            "eid": "eid",
            "p46_i0 Hand grip strength (left) ": "hand_grip_left_kg",
            "p47_i0 Hand grip strength (right)": "hand_grip_right_kg",
            "p924_i0 Usual walking pace": "usual_walking_pace",
            "ALM": "alm",
            "ALM2": "alm_height2",
        }

        with zf.open("xl/worksheets/sheet1.xml") as fh:
            for _, elem in ET.iterparse(fh, events=("end",)):
                if elem.tag != ns + "row":
                    continue

                cells = {}
                for cell in elem.findall(ns + "c"):
                    ref = cell.attrib.get("r", "")
                    value_node = cell.find(ns + "v")
                    if value_node is None:
                        continue
                    value = value_node.text
                    if cell.attrib.get("t") == "s" and value not in (None, ""):
                        value = shared_strings[int(value)]
                    cells[col_index(ref)] = value

                if elem.attrib.get("r") == "1":
                    max_col = max(cells) if cells else -1
                    headers = [cells.get(i, "") for i in range(max_col + 1)]
                    selected = {i: wanted[h] for i, h in enumerate(headers) if h in wanted}
                elif selected:
                    row = {out_col: cells.get(i, np.nan) for i, out_col in selected.items()}
                    if row.get("eid") not in (None, "", np.nan):
                        rows.append(row)
                elem.clear()

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=list(wanted.values()))
    df["eid"] = _num(df["eid"]).astype("Int64")
    if "usual_walking_pace" in df.columns:
        df["usual_walking_pace"] = df["usual_walking_pace"].map({
            "Slow pace": 1,
            "Steady average pace": 2,
            "Brisk pace": 3,
            "None of the above": np.nan,
            "Prefer not to answer": np.nan,
            "NA": np.nan,
        }).combine_first(_num(df["usual_walking_pace"]))
    for col in df.columns:
        if col != "eid":
            df[col] = _num(df[col])
    return df.dropna(subset=["eid"]).drop_duplicates(subset=["eid"], keep="first")


def build_supplement_table() -> pd.DataFrame:
    body = pd.read_csv(BODY_CSV, low_memory=False)
    body = body.rename(columns={
        "Participant ID": "eid",
        "Body mass index (BMI) | Instance 0(participant - p21001_i0)": "bmi_body_summary",
        "Weight | Instance 0": "weight_kg",
        "Standing height | Instance 0": "height_cm",
    })[["eid", "bmi_body_summary", "weight_kg", "height_cm"]]

    blood = pd.read_csv(BLOOD_COUNT_CSV, low_memory=False)
    blood = blood.rename(columns={
        "Participant ID": "eid",
        "Lymphocyte count | Instance 0": "lymphocyte_count",
        "Neutrophill count | Instance 0": "neutrophil_count",
    })[["eid", "lymphocyte_count", "neutrophil_count"]]

    biochem = pd.read_csv(BIOCHEM_CSV, low_memory=False)
    biochem = biochem.rename(columns={
        "Participant ID": "eid",
        "Glycated haemoglobin (HbA1c) | Instance 0": "hba1c_mmol_mol",
    })[["eid", "hba1c_mmol_mol"]]

    nutrition = pd.read_csv(NUTRITION_CSV, encoding="gb18030", low_memory=False)
    nutrition = nutrition.rename(columns={
        "PNI": "pni",
        "CONUT": "conut",
        "GNRI": "gnri",
    })[["eid", "pni", "conut", "gnri"]]

    sarcopenia = read_sarcopenia_xlsx(SARCOPENIA_XLSX)

    parts = [body, blood, biochem, nutrition, sarcopenia]
    supplement = parts[0].copy()
    for part in parts[1:]:
        supplement = supplement.merge(part, on="eid", how="outer")

    supplement["eid"] = _num(supplement["eid"]).astype("Int64")
    for col in supplement.columns:
        if col != "eid":
            supplement[col] = _num(supplement[col])
    return supplement.dropna(subset=["eid"]).drop_duplicates(subset=["eid"], keep="first")


def add_derived_indicators(df: pd.DataFrame) -> pd.DataFrame:
    sex = _num(df.get("sex", pd.Series(index=df.index, dtype=float)))
    age = _num(df.get("age", pd.Series(index=df.index, dtype=float)))
    bmi = _num(df.get("bmi", pd.Series(index=df.index, dtype=float)))
    weight = _num(df["weight_kg"])
    height = _num(df["height_cm"])
    waist = _num(df.get("waistline", pd.Series(index=df.index, dtype=float)))
    hypertension = _num(df.get("High_Blood_Pressure", pd.Series(index=df.index, dtype=float)))

    platelet = _num(df.get("plateletcount", pd.Series(index=df.index, dtype=float)))
    lymphocyte = _num(df["lymphocyte_count"])
    neutrophil = _num(df["neutrophil_count"])

    glucose_mmol = _num(df.get("glu", pd.Series(index=df.index, dtype=float)))
    tg_mmol = _num(df.get("triglycerides", pd.Series(index=df.index, dtype=float)))
    hdl_mmol = _num(df.get("hdl", pd.Series(index=df.index, dtype=float)))
    ldl_mmol = _num(df.get("ldl", pd.Series(index=df.index, dtype=float)))
    tc_mmol = _num(df.get("totalcholesterol", pd.Series(index=df.index, dtype=float)))
    hba1c = _num(df["hba1c_mmol_mol"])

    glucose_mgdl = glucose_mmol * 18.0
    tg_mgdl = tg_mmol * 88.5
    hdl_mgdl = hdl_mmol * 38.6
    hba1c_percent = 0.09148 * hba1c + 2.152

    male = sex == 1
    female = sex == 0
    df["hba1c_percent"] = hba1c_percent
    df["bmr_mifflin"] = np.nan
    df.loc[male, "bmr_mifflin"] = (
        10 * weight[male] + 6.25 * height[male] - 5 * age[male] + 5
    )
    df.loc[female, "bmr_mifflin"] = (
        10 * weight[female] + 6.25 * height[female] - 5 * age[female] - 161
    )
    df["sii"] = _safe_div(platelet * neutrophil, lymphocyte)
    df["arteriosclerosis_index"] = _safe_div(tc_mmol - hdl_mmol, hdl_mmol)
    df["atherogenic_index_plasma"] = _safe_log(_safe_div(tg_mmol, hdl_mmol), base="10")
    df["mets_ir"] = _safe_div(
        _safe_log((2 * glucose_mgdl + tg_mgdl) * bmi),
        _safe_log(hdl_mgdl),
    )
    df["ldl_hdl_ratio"] = _safe_div(ldl_mmol, hdl_mmol)
    df["neutrophil_lymphocyte_ratio"] = _safe_div(neutrophil, lymphocyte)
    df["tg_hdl_ratio_mgdl"] = _safe_div(tg_mgdl, hdl_mgdl)
    df["waist_height_ratio"] = _safe_div(waist, height)
    df["cardiometabolic_index"] = df["waist_height_ratio"] * df["tg_hdl_ratio_mgdl"]
    df["glucose_disposal_rate"] = (
        21.158 - (0.09 * waist) - (3.407 * hypertension) - (0.551 * hba1c_percent)
    )
    return df


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def update_target(path: Path, supplement: pd.DataFrame) -> dict:
    df = pd.read_csv(path, low_memory=False)
    original_shape = df.shape

    for col in SUPPLEMENT_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    df["eid"] = _num(df["eid"]).astype("Int64")
    merged = df.merge(supplement, on="eid", how="left")

    if "bmi" in merged.columns:
        merged["bmi"] = _num(merged["bmi_body_summary"]).combine_first(_num(merged["bmi"]))

    merged = add_derived_indicators(merged)

    # Put supplemental columns before time-to-event columns for readability.
    existing_cols = [c for c in df.columns if c in merged.columns]
    years_cols = [c for c in ["years_to_IHD", "years_to_AF"] if c in existing_cols]
    base_cols = [c for c in existing_cols if c not in years_cols]
    supp_cols = [c for c in SUPPLEMENT_COLUMNS if c in merged.columns]
    other_cols = [c for c in merged.columns if c not in base_cols + supp_cols + years_cols]
    merged = merged[base_cols + supp_cols + other_cols + years_cols]

    write_csv_atomic(merged, path)

    stats = {
        "file": str(path),
        "before_rows": original_shape[0],
        "before_cols": original_shape[1],
        "after_rows": merged.shape[0],
        "after_cols": merged.shape[1],
    }
    for col in SUPPLEMENT_COLUMNS:
        stats[f"{col}_non_null"] = int(merged[col].notna().sum()) if col in merged.columns else 0
    return stats


def run() -> None:
    supplement = build_supplement_table()
    print(f"[Step 2c] supplement rows: {len(supplement):,}")
    for target in TARGET_FILES:
        stats = update_target(target, supplement)
        print(
            f"[Step 2c] {Path(stats['file']).name}: "
            f"{stats['before_rows']:,}x{stats['before_cols']} -> "
            f"{stats['after_rows']:,}x{stats['after_cols']}"
        )
        for col in ["weight_kg", "height_cm", "lymphocyte_count", "neutrophil_count",
                    "pni", "conut", "gnri", "sii", "mets_ir", "glucose_disposal_rate"]:
            print(f"  - {col}: {stats.get(col + '_non_null', 0):,} non-null")


if __name__ == "__main__":
    run()
