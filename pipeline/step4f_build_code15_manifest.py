#!/usr/bin/env python3
"""Build CODE-15%-only prognosis manifests.

This script intentionally does not touch UKB paths. It consumes CODE's
`exams.csv` and writes CODE-only manifests under external_data/code15_manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external_data"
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
    death = out["death"].astype(bool)
    timey = pd.to_numeric(out["timey"], errors="coerce")
    for h in horizons:
        within = death & timey.notna() & (timey <= h)
        eligible = timey.notna() & ((timey >= h) | within)
        out[f"death_{h}y"] = within.astype("Int8")
        out[f"death_{h}y_eligible"] = eligible.astype("Int8")
    return out


def build_manifest(exams_csv: Path, out_dir: Path, horizons: tuple[int, ...], seed: int) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(exams_csv, low_memory=False)
    required = {"exam_id", "patient_id", "death", "timey", "trace_file"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing CODE columns: {missing}")
    df["exam_id"] = pd.to_numeric(df["exam_id"], errors="coerce").astype("Int64")
    df["patient_id"] = pd.to_numeric(df["patient_id"], errors="coerce").astype("Int64")
    df = df[df["exam_id"].notna() & df["patient_id"].notna()].copy()
    df["death"] = df["death"].astype(bool)
    df["timey"] = pd.to_numeric(df["timey"], errors="coerce")
    df["split"] = df["patient_id"].map(lambda x: split_patient(x, seed))
    df = add_horizon_labels(df, horizons)

    raw_dir = EXT / "code15_raw" / "extracted"
    df["trace_path"] = df["trace_file"].map(lambda x: str(raw_dir / str(x)))
    df["trace_file_extracted"] = df["trace_path"].map(lambda x: Path(x).exists())

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "code15_mortality_manifest.csv"
    df.to_csv(manifest_path, index=False)

    summary = {
        "rows": int(len(df)),
        "patients": int(df["patient_id"].nunique()),
        "exams_csv": str(exams_csv),
        "manifest": str(manifest_path),
        "horizons_years": list(horizons),
        "split_rows": df["split"].value_counts().to_dict(),
        "split_patients": df.drop_duplicates("patient_id")["split"].value_counts().to_dict(),
        "trace_files": sorted(df["trace_file"].dropna().astype(str).unique().tolist()),
        "trace_files_extracted": sorted(df.loc[df["trace_file_extracted"], "trace_file"].dropna().astype(str).unique().tolist()),
        "death_events": int(df["death"].sum()),
        "death_rate": float(df["death"].mean()),
        "timey_median": float(df["timey"].median()),
    }
    for h in horizons:
        elig = df[f"death_{h}y_eligible"] == 1
        summary[f"death_{h}y_eligible"] = int(elig.sum())
        summary[f"death_{h}y_positive"] = int(df.loc[elig, f"death_{h}y"].sum())
        summary[f"death_{h}y_positive_rate"] = float(df.loc[elig, f"death_{h}y"].mean()) if elig.any() else None
        summary[f"death_{h}y_by_split"] = df.loc[elig].groupby("split")[f"death_{h}y"].agg(["count", "sum"]).to_dict()
    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CODE-15%-only mortality manifest.")
    parser.add_argument("--exams-csv", type=Path, default=EXT / "code15_raw" / "extracted" / "exams.csv")
    parser.add_argument("--out-dir", type=Path, default=EXT / "code15_manifests")
    parser.add_argument("--horizons", nargs="+", type=int, default=list(DEFAULT_HORIZONS))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    horizons = tuple(sorted(set(args.horizons)))
    _, summary = build_manifest(args.exams_csv, args.out_dir, horizons, args.seed)
    summary_path = args.out_dir / "code15_mortality_manifest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[code15-manifest] wrote {summary['manifest']}")


if __name__ == "__main__":
    main()
