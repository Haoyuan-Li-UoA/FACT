#!/usr/bin/env python3
"""Match community three-label package to the cleaned community manifest.

Inputs:
  community_row_data/社区数据_三标签整理.zip
  community_data_clean/cohort_manifest.csv

Outputs:
  community_data_clean/community_clean_three_labels.csv
  community_data_clean/community_raw_to_clean_label_match.csv
  community_data_clean/cohort_manifest_with_three_labels.csv
  community_data_clean/community_three_label_match_report.txt
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "community_row_data" / "社区数据_三标签整理.zip"
OUT_DIR = ROOT / "community_data_clean"
MANIFEST_PATH = OUT_DIR / "cohort_manifest.csv"

XLSX_NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
RELS_NS = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}


def zip_name(info_name: str) -> str:
    """Return a readable name for zip entries with missing UTF-8 flag."""
    try:
        return info_name.encode("cp437").decode("utf-8")
    except UnicodeError:
        return info_name


def find_zip_entry(zf: ZipFile, suffix: str) -> str:
    for info in zf.infolist():
        if zip_name(info.filename).endswith(suffix):
            return info.filename
    raise FileNotFoundError(f"Could not find zip entry ending with {suffix!r}")


def read_csv_from_zip(zf: ZipFile, suffix: str) -> pd.DataFrame:
    entry = find_zip_entry(zf, suffix)
    return pd.read_csv(io.BytesIO(zf.read(entry)))


def xlsx_col_index(cell_ref: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    value = 0
    for char in letters:
        value = value * 26 + ord(char) - ord("A") + 1
    return value - 1


def read_sheet_xlsx_bytes(blob: bytes, sheet_name: str | None = None) -> pd.DataFrame:
    """Read a simple XLSX worksheet without requiring openpyxl.

    ``sheet_name=None`` preserves the historical behaviour of reading the
    first worksheet.  Named-sheet support is used by the linkage audit to
    read the exact cohort sheet that was used to assign the local eids.
    """
    with ZipFile(io.BytesIO(blob)) as xlsx:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in xlsx.namelist():
            root = ET.fromstring(xlsx.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", XLSX_NS):
                text = "".join(t.text or "" for t in si.iter(f"{{{XLSX_NS['a']}}}t"))
                shared_strings.append(text)

        workbook = ET.fromstring(xlsx.read("xl/workbook.xml"))
        sheets = workbook.findall("a:sheets/a:sheet", XLSX_NS)
        if not sheets:
            raise ValueError("Workbook has no worksheets")
        if sheet_name is None:
            sheet = sheets[0]
        else:
            sheet = next((item for item in sheets if item.attrib.get("name") == sheet_name), None)
            if sheet is None:
                available = [item.attrib.get("name", "") for item in sheets]
                raise ValueError(f"Worksheet {sheet_name!r} not found; available={available}")
        rel_id = sheet.attrib[f"{{{XLSX_NS['r']}}}id"]
        rels = ET.fromstring(xlsx.read("xl/_rels/workbook.xml.rels"))
        target = None
        for rel in rels.findall("rel:Relationship", RELS_NS):
            if rel.attrib["Id"] == rel_id:
                target = rel.attrib["Target"]
                break
        if target is None:
            raise ValueError("Could not locate first worksheet")
        if target.startswith("/"):
            sheet_path = target.lstrip("/")
        elif target.startswith("xl/"):
            sheet_path = target
        else:
            sheet_path = f"xl/{target}"

        sheet_root = ET.fromstring(xlsx.read(sheet_path))
        rows: list[list[str]] = []
        for row in sheet_root.findall(".//a:sheetData/a:row", XLSX_NS):
            values: list[str] = []
            for cell in row.findall("a:c", XLSX_NS):
                idx = xlsx_col_index(cell.attrib.get("r", "A1"))
                while len(values) <= idx:
                    values.append("")
                cell_type = cell.attrib.get("t")
                value_node = cell.find("a:v", XLSX_NS)
                if cell_type == "inlineStr":
                    text_node = cell.find(".//a:t", XLSX_NS)
                    value = text_node.text if text_node is not None else ""
                elif value_node is None:
                    value = ""
                elif cell_type == "s":
                    value = shared_strings[int(value_node.text)]
                else:
                    value = value_node.text or ""
                values[idx] = value
            rows.append(values)

    if not rows:
        return pd.DataFrame()
    header = [str(x).strip() for x in rows[0]]
    data = rows[1:]
    width = len(header)
    data = [row + [""] * (width - len(row)) if len(row) < width else row[:width] for row in data]
    return pd.DataFrame(data, columns=header)


def read_first_sheet_xlsx_bytes(blob: bytes) -> pd.DataFrame:
    """Backward-compatible wrapper for the original first-sheet reader."""
    return read_sheet_xlsx_bytes(blob, sheet_name=None)


def read_xlsx_from_zip(zf: ZipFile, suffix: str) -> pd.DataFrame:
    entry = find_zip_entry(zf, suffix)
    return read_first_sheet_xlsx_bytes(zf.read(entry))


def norm_birth(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return re.sub(r"\D", "", text)


def make_key(name, birth) -> str:
    return f"{str(name).strip()}_{norm_birth(birth)}"


def to_int_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)


def read_raw_label_tables(zf: ZipFile) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_parts = []
    for suffix, community in [
        ("01_预测标签/副本西航港社区IHD名单_加诊断预测.xlsx", "西航港"),
        ("01_预测标签/副本肖家河社区-IHD名单(1)_加诊断预测.xlsx", "肖家河"),
    ]:
        df = read_xlsx_from_zip(zf, suffix)
        df["raw_community"] = community
        df["raw_key"] = df.apply(lambda r: make_key(r.get("id", ""), r.get("出生日期", "")), axis=1)
        pred_parts.append(df[["raw_community", "raw_key", "id", "出生日期", "诊断", "预测"]])
    pred = pd.concat(pred_parts, ignore_index=True)
    pred["diagnosis_label_raw"] = to_int_series(pred["诊断"])
    pred["prediction_label_raw"] = to_int_series(pred["预测"])

    prior_parts = []
    for suffix, community in [
        ("原始名单文件/eid_西航港社区IHD名单_加既往随访得病.xlsx", "西航港"),
        ("原始名单文件/eid_肖家河社区IHD名单_加既往随访得病.xlsx", "肖家河"),
    ]:
        df = read_xlsx_from_zip(zf, suffix)
        df["raw_community"] = community
        if "key" not in df.columns:
            df["key"] = df.apply(lambda r: make_key(r.get("id", ""), r.get("出生日期", "")), axis=1)
        prior_parts.append(df[["raw_community", "key", "eid", "社区", "既往得病", "随访得病"]])
    prior = pd.concat(prior_parts, ignore_index=True).rename(columns={"key": "raw_key"})
    prior["eid"] = pd.to_numeric(prior["eid"], errors="coerce").astype("Int64")
    prior["prior_label_raw"] = to_int_series(prior["既往得病"])
    prior["incident_label_raw"] = to_int_series(prior["随访得病"])

    # Three duplicated eids are resolved with positive-priority max, matching the zip README.
    prior_by_key = (
        prior.groupby(["raw_community", "raw_key", "eid"], dropna=False)
        .agg(
            matched_community=("社区", "first"),
            prior_label_raw=("prior_label_raw", "max"),
            incident_label_raw=("incident_label_raw", "max"),
        )
        .reset_index()
    )

    raw = pred.merge(prior_by_key, on=["raw_community", "raw_key"], how="outer")
    raw["raw_row_source"] = "prediction_and_or_eid_bridge"
    raw["prevalent_label_raw"] = raw[["diagnosis_label_raw", "prior_label_raw"]].max(axis=1, skipna=True)
    raw["diagnosis_equals_prior"] = raw["diagnosis_label_raw"].eq(raw["prior_label_raw"])
    return raw, prior


def build_clean_label_table(zf: ZipFile, manifest: pd.DataFrame) -> pd.DataFrame:
    labels = read_csv_from_zip(zf, "总表/社区数据_三标签总表.csv")
    keep = labels[["eid", "诊断", "预测", "既往得病", "随访得病", "in_ihd_list"]].copy()
    keep = keep.rename(
        columns={
            "诊断": "diagnosis_label",
            "预测": "prediction_label",
            "既往得病": "prior_label",
            "随访得病": "incident_label",
        }
    )
    for col in ["diagnosis_label", "prediction_label", "prior_label", "incident_label", "in_ihd_list"]:
        keep[col] = to_int_series(keep[col])
    keep["prevalent_label"] = keep[["diagnosis_label", "prior_label"]].max(axis=1)
    keep["diagnosis_equals_prior"] = keep["diagnosis_label"].eq(keep["prior_label"])

    xy = manifest[manifest["community"].isin(["xihanggang", "xiaojiahe"])].copy()
    xy["eid"] = pd.to_numeric(xy["original_id"], errors="coerce").astype(int)
    clean = xy.merge(keep, on="eid", how="left", validate="one_to_one")
    clean["label_source"] = "社区数据_三标签整理.zip"
    return clean


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)

    with ZipFile(ZIP_PATH) as zf:
        clean_labels = build_clean_label_table(zf, manifest)
        raw_labels, raw_eid_rows = read_raw_label_tables(zf)

    raw_match = raw_labels.merge(
        clean_labels[
            [
                "eid",
                "ecg_id",
                "community",
                "original_id",
                "ihd_label",
                "diagnosis_label",
                "prediction_label",
                "prior_label",
                "prevalent_label",
                "incident_label",
                "in_ihd_list",
            ]
        ],
        on="eid",
        how="left",
        validate="many_to_one",
        suffixes=("_raw", "_clean"),
    )
    raw_match["matched_clean"] = raw_match["ecg_id"].notna()
    raw_match["raw_prevalent_matches_clean"] = raw_match["prevalent_label_raw"].eq(
        raw_match["prevalent_label"]
    )
    raw_match["raw_incident_matches_clean"] = raw_match["incident_label_raw"].eq(
        raw_match["incident_label"]
    )

    clean_out_cols = [
        "ecg_id",
        "community",
        "original_id",
        "eid",
        "ihd_label",
        "diagnosis_label",
        "prior_label",
        "prevalent_label",
        "prediction_label",
        "incident_label",
        "in_ihd_list",
        "diagnosis_equals_prior",
        "label_source",
        "ecg_source",
        "layout_flag",
        "has_ecg",
        "ecg_png_path",
    ]
    clean_labels[clean_out_cols].to_csv(OUT_DIR / "community_clean_three_labels.csv", index=False)

    raw_out_cols = [
        "raw_community",
        "raw_key",
        "raw_row_source",
        "id",
        "出生日期",
        "eid",
        "ecg_id",
        "community",
        "diagnosis_label_raw",
        "prior_label_raw",
        "prevalent_label_raw",
        "prediction_label_raw",
        "incident_label_raw",
        "diagnosis_label",
        "prior_label",
        "prevalent_label",
        "prediction_label",
        "incident_label",
        "diagnosis_equals_prior",
        "matched_clean",
        "raw_prevalent_matches_clean",
        "raw_incident_matches_clean",
    ]
    raw_match[raw_out_cols].to_csv(OUT_DIR / "community_raw_to_clean_label_match.csv", index=False)

    augmented = manifest.merge(
        clean_labels[
            [
                "ecg_id",
                "diagnosis_label",
                "prior_label",
                "prevalent_label",
                "prediction_label",
                "incident_label",
                "in_ihd_list",
                "label_source",
            ]
        ],
        on="ecg_id",
        how="left",
    )
    sj_mask = augmented["community"].eq("shangjin")
    augmented.loc[sj_mask, "prevalent_label"] = augmented.loc[sj_mask, "ihd_label"]
    augmented.loc[sj_mask, "label_source"] = "existing_shangjin_group"
    augmented.to_csv(OUT_DIR / "cohort_manifest_with_three_labels.csv", index=False)

    report = [
        "=== Community three-label matching report ===",
        f"Clean XHG/XJH rows: {len(clean_labels)}",
        f"Clean rows missing zip labels: {clean_labels['diagnosis_label'].isna().sum()}",
        f"Raw union rows (diagnosis/prediction list plus eid bridge): {len(raw_labels)}",
        f"Raw rows matched to clean eid/ecg_id: {int(raw_match['matched_clean'].sum())}",
        f"Raw rows not matched to clean: {int((~raw_match['matched_clean']).sum())}",
        f"Unique clean eids represented in raw matched rows: {raw_match.loc[raw_match['matched_clean'], 'eid'].nunique()}",
        f"Raw eid bridge rows: {len(raw_eid_rows)}",
        "",
        "Clean label positives (XHG/XJH 5038):",
        f"  diagnosis_label: {int(clean_labels['diagnosis_label'].sum())}",
        f"  prior_label: {int(clean_labels['prior_label'].sum())}",
        f"  prevalent_label=max(diagnosis, prior): {int(clean_labels['prevalent_label'].sum())}",
        f"  prediction_label: {int(clean_labels['prediction_label'].sum())}",
        f"  incident_label: {int(clean_labels['incident_label'].sum())}",
        "",
        "Consistency checks:",
        f"  diagnosis != prior in clean table: {int((~clean_labels['diagnosis_equals_prior']).sum())}",
        f"  raw prevalent != clean prevalent among matched rows: {int((~raw_match.loc[raw_match['matched_clean'], 'raw_prevalent_matches_clean']).sum())}",
        f"  raw incident != clean incident among matched rows: {int((~raw_match.loc[raw_match['matched_clean'], 'raw_incident_matches_clean']).sum())}",
        "",
        "Outputs:",
        "  community_data_clean/community_clean_three_labels.csv",
        "  community_data_clean/community_raw_to_clean_label_match.csv",
        "  community_data_clean/cohort_manifest_with_three_labels.csv",
    ]
    (OUT_DIR / "community_three_label_match_report.txt").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
