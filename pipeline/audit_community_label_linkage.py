#!/usr/bin/env python3
"""Audit the community IHD label linkage before external validation.

The audit is deliberately independent of model predictions.  It checks the
327 raw-list rows that were not connected to the cleaned cohort using the
same source worksheets that created local eids, and it documents the actual
meaning of the delivered label columns.

No labels are rewritten by this script.  Conservative candidate links are
reported separately and require source-owner adjudication before use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from match_community_three_labels import (
    make_key,
    norm_birth,
    read_raw_label_tables,
    read_sheet_xlsx_bytes,
)


ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "community_row_data" / "社区数据_三标签整理.zip"
CLEAN_LABELS = ROOT / "community_data_clean" / "community_clean_three_labels.csv"
MANIFEST = ROOT / "community_data_clean" / "cohort_manifest.csv"
CLINICAL = ROOT / "community_data_clean" / "clinical_features.csv"
XHG_SOURCE = ROOT / "community_row_data" / "xhg.ecgdata" / "0830西航港社区队列2022年基线-随访-AF数据整理过程（终）.xlsx"
XJH_SOURCE = ROOT / "community_row_data" / "xjh.ecgdata" / "0830肖家河社区队列2021年基线-随访数据整理（终）.xlsx"
OUT_DIR = ROOT / "community_data_clean" / "audits"


def split_key(value: object) -> tuple[str, str]:
    text = str(value).strip()
    if "_" not in text:
        return text, ""
    name, birth = text.rsplit("_", 1)
    return name.strip(), norm_birth(birth)


def subject_hash(community: str, raw_key: str) -> str:
    payload = f"{community}|{raw_key}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def source_key_frame(manifest: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct clean-cohort name/DOB keys without exporting PII."""
    xhg = read_sheet_xlsx_bytes(XHG_SOURCE.read_bytes(), "纳入分析的数据")
    xjh = read_sheet_xlsx_bytes(XJH_SOURCE.read_bytes(), "纳入分析的数据")

    frames = [
        pd.DataFrame(
            {
                "raw_community": "西航港",
                "eid": np.arange(1, len(xhg) + 1, dtype=int),
                "raw_key": xhg["ID"].astype(str).str.strip(),
            }
        ),
        pd.DataFrame(
            {
                "raw_community": "肖家河",
                "eid": np.arange(4013, 4013 + len(xjh), dtype=int),
                "raw_key": xjh["ID"].astype(str).str.strip(),
            }
        ),
    ]
    source = pd.concat(frames, ignore_index=True)
    eligible = pd.to_numeric(
        manifest.loc[manifest["community"].isin(["xihanggang", "xiaojiahe"]), "original_id"],
        errors="coerce",
    ).dropna().astype(int)
    source = source[source["eid"].isin(set(eligible))].copy()
    source[["name", "birth"]] = pd.DataFrame(
        [split_key(value) for value in source["raw_key"]], index=source.index
    )
    return source


def linkage_audit(raw: pd.DataFrame, source: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    exact_lookup = source.groupby(["raw_community", "raw_key"])["eid"].agg(list)
    name_lookup = source.groupby(["raw_community", "name"])["eid"].agg(list)
    clean_eids = set(source["eid"].astype(int))

    rows = []
    for item in raw.itertuples(index=False):
        name, birth = split_key(item.raw_key)
        exact = exact_lookup.get((item.raw_community, item.raw_key), [])
        name_only = name_lookup.get((item.raw_community, name), [])
        bridge_eid = int(item.eid) if pd.notna(item.eid) else None
        if bridge_eid is not None and bridge_eid in clean_eids:
            status = "existing_eid_bridge_in_clean"
        elif bridge_eid is not None:
            status = "existing_eid_bridge_excluded_from_clean"
        elif len(exact) == 1:
            status = "new_exact_name_dob_match"
        elif len(exact) > 1:
            status = "ambiguous_exact_name_dob"
        elif len(name_only) == 1:
            status = "name_only_candidate_not_accepted"
        elif len(name_only) > 1:
            status = "ambiguous_name_only_not_accepted"
        else:
            status = "not_in_clean_by_available_keys"
        rows.append(
            {
                "subject_hash": subject_hash(item.raw_community, item.raw_key),
                "raw_community": item.raw_community,
                "bridge_eid": bridge_eid,
                "status": status,
                "exact_candidate_count": len(exact),
                "name_only_candidate_count": len(name_only),
                "diagnosis_label_raw": item.diagnosis_label_raw,
                "prior_label_raw": item.prior_label_raw,
                "prevalent_label_raw": item.prevalent_label_raw,
                "prediction_label_raw": item.prediction_label_raw,
                "incident_label_raw": item.incident_label_raw,
            }
        )
    audit = pd.DataFrame(rows)
    unmatched = audit[audit["bridge_eid"].isna()]
    not_matched_clean = audit[~audit["status"].eq("existing_eid_bridge_in_clean")]
    summary = {
        "raw_union_rows": int(len(audit)),
        "rows_with_existing_eid_bridge": int(audit["bridge_eid"].notna().sum()),
        "existing_eid_bridge_in_clean": int((audit["status"] == "existing_eid_bridge_in_clean").sum()),
        "existing_eid_bridge_excluded_from_clean": int((audit["status"] == "existing_eid_bridge_excluded_from_clean").sum()),
        "raw_rows_not_matched_to_clean": int(len(not_matched_clean)),
        "rows_without_eid_bridge": int(audit["bridge_eid"].isna().sum()),
        "new_exact_name_dob_matches": int((unmatched["status"] == "new_exact_name_dob_match").sum()),
        "name_only_candidates_not_accepted": int((unmatched["status"] == "name_only_candidate_not_accepted").sum()),
        "ambiguous_name_only_not_accepted": int((unmatched["status"] == "ambiguous_name_only_not_accepted").sum()),
        "not_in_clean_by_available_keys": int((unmatched["status"] == "not_in_clean_by_available_keys").sum()),
        "unbridged_prevalent_positive_rows": int(unmatched["prevalent_label_raw"].fillna(0).sum()),
        "unbridged_incident_positive_rows": int(unmatched["incident_label_raw"].fillna(0).sum()),
    }
    return audit, summary


def cohort_summary(labels: pd.DataFrame, clinical: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # ``clinical_features.csv`` also contains Shangjin repeated visits; this
    # audit is explicitly the 5038-row XHG/XJH cohort and therefore filters
    # before enforcing one-to-one linkage.
    clinical_xy = clinical.loc[
        clinical["ecg_id"].isin(set(labels["ecg_id"])), ["ecg_id", "age", "sex"]
    ].drop_duplicates("ecg_id", keep="first")
    df = labels.merge(clinical_xy, on="ecg_id", how="left", validate="one_to_one")
    age = pd.to_numeric(df["age"], errors="coerce")
    bins = [0, 49, 59, 69, 79, np.inf]
    names = ["<50", "50-59", "60-69", "70-79", "80+"]
    df["age_group"] = pd.cut(age, bins=bins, labels=names)
    age_table = (
        df.groupby("age_group", observed=False)
        .agg(
            n=("ecg_id", "size"),
            prevalent_positive=("prevalent_label", "sum"),
            incident_positive=("incident_label", "sum"),
        )
        .reset_index()
    )
    age_table["prevalent_rate"] = age_table["prevalent_positive"] / age_table["n"]
    age_table["incident_rate"] = age_table["incident_positive"] / age_table["n"]
    sex = pd.to_numeric(df["sex"], errors="coerce")
    summary = {
        "n": int(len(df)),
        "age_nonmissing": int(age.notna().sum()),
        "age_mean": float(age.mean()),
        "age_sd": float(age.std()),
        "age_median": float(age.median()),
        "female_or_code0_fraction": float((sex == 0).mean()),
        "prevalent_positive": int(df["prevalent_label"].sum()),
        "prevalent_rate": float(df["prevalent_label"].mean()),
        "incident_positive": int(df["incident_label"].sum()),
        "incident_rate": float(df["incident_label"].mean()),
    }
    return age_table, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    labels = pd.read_csv(CLEAN_LABELS)
    clinical = pd.read_csv(CLINICAL)
    source = source_key_frame(manifest)
    with ZipFile(ZIP_PATH) as zf:
        raw, _ = read_raw_label_tables(zf)

    audit, linkage = linkage_audit(raw, source)
    age_table, cohort = cohort_summary(labels, clinical)

    label_semantics = {
        "diagnosis_label": "IHD diagnosis in the delivered main table",
        "prior_label": "IHD present before/baseline (prevalent outcome component)",
        "prevalent_label": "max(diagnosis_label, prior_label); T1 reference label",
        "prediction_label": "an earlier model prediction, not a ground-truth outcome; excluded from baseline evaluation",
        "incident_label": "new IHD during follow-up; T2 reference label, with candidate-list ascertainment limitation",
    }
    report = {"linkage": linkage, "cohort": cohort, "label_semantics": label_semantics}
    audit.to_csv(args.out_dir / "community_linkage_audit_hashed.csv", index=False)
    age_table.to_csv(args.out_dir / "community_age_stratified_prevalence.csv", index=False)
    (args.out_dir / "community_label_linkage_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Community label/linkage P0 audit",
        "",
        "This audit is blind to model scores and does not rewrite labels.",
        "",
        "## Linkage",
        "",
    ]
    md.extend(f"- {key}: {value}" for key, value in linkage.items())
    md += [
        "",
        "Exact community + name + date-of-birth matching found no new clean-cohort links among rows without an eid bridge. Name-only candidates are retained for source-owner adjudication and are not accepted automatically.",
        "",
        "## Label semantics",
        "",
    ]
    md.extend(f"- `{key}`: {value}" for key, value in label_semantics.items())
    md += ["", "## Cohort", ""]
    md.extend(f"- {key}: {value}" for key, value in cohort.items())
    md += ["", "Age-stratified aggregate results are in `community_age_stratified_prevalence.csv`.", ""]
    (args.out_dir / "community_label_linkage_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
