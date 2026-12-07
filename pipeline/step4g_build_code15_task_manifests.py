#!/usr/bin/env python3
"""Build CODE-15% task-suite manifests with patient-level splits.

CODE-15% contains ECG-level rhythm/conduction labels for every exam, but the
mortality follow-up fields (`death`, `timey`) are present for only one index
ECG per patient. The public `exams.csv` available here does not include ECG
dates, so temporal "prior" and "future ECG diagnosis" tasks are audited but
not emitted as strict training manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external_data"
DIAG_LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF", "normal_ecg"]
DISEASE_LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
DEFAULT_HORIZONS = (1, 5, 10)


def stable_unit(value: str, seed: int) -> float:
    raw = f"{seed}:{value}".encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:12]
    return int(digest, 16) / float(16**12)


def split_patient(patient_id, seed: int) -> str:
    u = stable_unit(str(patient_id), seed)
    if u < 0.70:
        return "train"
    if u < 0.85:
        return "val"
    return "test"


def add_horizon_labels(df: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    out = df.copy()
    death = out["death"].fillna(False).astype(bool)
    timey = pd.to_numeric(out["timey"], errors="coerce")
    for h in horizons:
        within = death & timey.notna() & (timey <= h)
        eligible = timey.notna() & ((timey >= h) | within)
        out[f"death_{h}y"] = within.astype("Int8")
        out[f"death_{h}y_eligible"] = eligible.astype("Int8")
    return out


def label_summary(df: pd.DataFrame, labels: list[str]) -> dict:
    out = {}
    for label in labels:
        y = df[label].fillna(False).astype(bool)
        out[label] = {
            "n": int(y.notna().sum()),
            "positive": int(y.sum()),
            "positive_rate": float(y.mean()) if len(y) else None,
            "by_split": df.assign(_y=y).groupby("split")["_y"].agg(["count", "sum"]).to_dict(),
        }
    return out


def split_overlap(df: pd.DataFrame) -> dict:
    sets = {split: set(g["patient_id"].astype(str)) for split, g in df.groupby("split")}
    rows = {}
    names = sorted(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            rows[f"{a}_{b}"] = int(len(sets[a] & sets[b]))
    return rows


def build_manifests(exams_csv: Path, out_dir: Path, seed: int, horizons: tuple[int, ...]) -> dict:
    df = pd.read_csv(exams_csv, low_memory=False)
    required = {"exam_id", "patient_id", "death", "timey", "trace_file", *DIAG_LABELS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing CODE columns: {missing}")

    df["exam_id"] = pd.to_numeric(df["exam_id"], errors="coerce").astype("Int64")
    df["patient_id"] = pd.to_numeric(df["patient_id"], errors="coerce").astype("Int64")
    df = df[df["exam_id"].notna() & df["patient_id"].notna()].copy()
    df["timey"] = pd.to_numeric(df["timey"], errors="coerce")
    df["has_mortality_followup"] = df["timey"].notna()
    df["split"] = df["patient_id"].map(lambda x: split_patient(x, seed))
    for label in DIAG_LABELS:
        df[label] = df[label].fillna(False).astype(bool)
    df["any_current_ecg_disease"] = df[DISEASE_LABELS].any(axis=1)

    raw_dir = EXT / "code15_raw" / "extracted"
    df["trace_path"] = df["trace_file"].map(lambda x: str(raw_dir / str(x)))
    df["trace_file_extracted"] = df["trace_path"].map(lambda x: Path(x).exists())

    out_dir.mkdir(parents=True, exist_ok=True)

    patient_split = df[["patient_id", "split"]].drop_duplicates("patient_id").sort_values("patient_id")
    patient_split_path = out_dir / "code15_patient_split.csv"
    patient_split.to_csv(patient_split_path, index=False)

    task1_cols = [
        "exam_id",
        "patient_id",
        "split",
        "trace_file",
        "trace_path",
        "trace_file_extracted",
        "age",
        "is_male",
        "nn_predicted_age",
        *DIAG_LABELS,
    ]
    task1 = df[[c for c in task1_cols if c in df.columns]].copy()
    task1_path = out_dir / "code15_task1_current_ecg_diagnosis_manifest.csv"
    task1.to_csv(task1_path, index=False)
    task1_recovered = task1[task1["trace_file_extracted"]].copy()
    task1_recovered_path = out_dir / "code15_task1_current_ecg_diagnosis_recovered_manifest.csv"
    task1_recovered.to_csv(task1_recovered_path, index=False)

    mortality = add_horizon_labels(df[df["has_mortality_followup"]].copy(), horizons)
    task4_cols = [
        "exam_id",
        "patient_id",
        "split",
        "trace_file",
        "trace_path",
        "trace_file_extracted",
        "age",
        "is_male",
        "nn_predicted_age",
        *DIAG_LABELS,
        "any_current_ecg_disease",
        "death",
        "timey",
    ]
    for h in horizons:
        task4_cols += [f"death_{h}y", f"death_{h}y_eligible"]
    task4 = mortality[[c for c in task4_cols if c in mortality.columns]].copy()
    task4_path = out_dir / "code15_task4_index_mortality_manifest.csv"
    task4.to_csv(task4_path, index=False)
    task4_recovered = task4[task4["trace_file_extracted"]].copy()
    task4_recovered_path = out_dir / "code15_task4_index_mortality_recovered_manifest.csv"
    task4_recovered.to_csv(task4_recovered_path, index=False)

    task4_current_disease = task4[task4["any_current_ecg_disease"]].copy()
    task4_current_disease_path = out_dir / "code15_task4_current_disease_mortality_manifest.csv"
    task4_current_disease.to_csv(task4_current_disease_path, index=False)
    task4_current_disease_recovered = task4_recovered[task4_recovered["any_current_ecg_disease"]].copy()
    task4_current_disease_recovered_path = out_dir / "code15_task4_current_disease_mortality_recovered_manifest.csv"
    task4_current_disease_recovered.to_csv(task4_current_disease_recovered_path, index=False)

    multi = df.groupby("patient_id").agg(
        exams=("exam_id", "size"),
        labeled=("has_mortality_followup", "sum"),
        any_af=("AF", "any"),
        any_disease=("any_current_ecg_disease", "any"),
    )
    multi_ecg = multi[multi["exams"] > 1]
    temporal_blockers = {
        "strict_prior_disease_task_buildable": False,
        "strict_future_ecg_disease_task_buildable": False,
        "reason": "CODE exams.csv in this local copy has no ECG acquisition date or chronological exam order.",
        "multi_ecg_patients": int(len(multi_ecg)),
        "multi_ecg_patients_with_any_af": int(multi_ecg["any_af"].sum()),
        "multi_ecg_patients_with_any_disease": int(multi_ecg["any_disease"].sum()),
        "patients_with_more_than_one_mortality_labeled_ecg": int((multi["labeled"] > 1).sum()),
    }

    disease_prog = {}
    for label in DISEASE_LABELS:
        cohort = mortality[mortality[label]].copy()
        disease_prog[label] = {
            "rows": int(len(cohort)),
            "patients": int(cohort["patient_id"].nunique()),
            "split_rows": cohort["split"].value_counts().to_dict(),
        }
        for h in horizons:
            elig = cohort[f"death_{h}y_eligible"] == 1
            disease_prog[label][f"death_{h}y_eligible"] = int(elig.sum())
            disease_prog[label][f"death_{h}y_positive"] = int(cohort.loc[elig, f"death_{h}y"].sum())

    summary = {
        "exams_csv": str(exams_csv),
        "seed": seed,
        "patient_split": str(patient_split_path),
        "task1_current_ecg_diagnosis_manifest": str(task1_path),
        "task1_current_ecg_diagnosis_recovered_manifest": str(task1_recovered_path),
        "task4_index_mortality_manifest": str(task4_path),
        "task4_index_mortality_recovered_manifest": str(task4_recovered_path),
        "task4_current_disease_mortality_manifest": str(task4_current_disease_path),
        "task4_current_disease_mortality_recovered_manifest": str(task4_current_disease_recovered_path),
        "rows": int(len(df)),
        "patients": int(df["patient_id"].nunique()),
        "patient_split_counts": patient_split["split"].value_counts().to_dict(),
        "patient_split_overlap": split_overlap(patient_split),
        "trace_files_extracted": sorted(df.loc[df["trace_file_extracted"], "trace_file"].astype(str).unique().tolist()),
        "task1": {
            "rows": int(len(task1)),
            "patients": int(task1["patient_id"].nunique()),
            "recovered_rows": int(len(task1_recovered)),
            "recovered_patients": int(task1_recovered["patient_id"].nunique()),
            "label_summary": label_summary(task1, DIAG_LABELS),
            "recovered_label_summary": label_summary(task1_recovered, DIAG_LABELS),
        },
        "task2_prior_disease_from_current_ecg": temporal_blockers,
        "task3_future_ecg_disease_from_current_ecg": temporal_blockers,
        "task4": {
            "index_mortality_rows": int(len(task4)),
            "index_mortality_patients": int(task4["patient_id"].nunique()),
            "index_mortality_recovered_rows": int(len(task4_recovered)),
            "index_mortality_recovered_patients": int(task4_recovered["patient_id"].nunique()),
            "current_disease_rows": int(len(task4_current_disease)),
            "current_disease_patients": int(task4_current_disease["patient_id"].nunique()),
            "current_disease_recovered_rows": int(len(task4_current_disease_recovered)),
            "current_disease_recovered_patients": int(task4_current_disease_recovered["patient_id"].nunique()),
            "disease_specific_current_ecg_cohorts": disease_prog,
        },
    }
    for h in horizons:
        elig = task4[f"death_{h}y_eligible"] == 1
        summary["task4"][f"death_{h}y_eligible"] = int(elig.sum())
        summary["task4"][f"death_{h}y_positive"] = int(task4.loc[elig, f"death_{h}y"].sum())

    summary_path = out_dir / "code15_task_suite_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CODE-15% task-suite manifests.")
    parser.add_argument("--exams-csv", type=Path, default=EXT / "code15_raw" / "extracted" / "exams.csv")
    parser.add_argument("--out-dir", type=Path, default=EXT / "code15_manifests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizons", nargs="+", type=int, default=list(DEFAULT_HORIZONS))
    args = parser.parse_args()

    summary = build_manifests(args.exams_csv, args.out_dir, args.seed, tuple(sorted(set(args.horizons))))
    print(json.dumps(summary, indent=2))
    print(f"[code15-task-suite] wrote {args.out_dir / 'code15_task_suite_summary.json'}")


if __name__ == "__main__":
    main()
