#!/usr/bin/env python3
"""Build the modeling manifest for the high-quality balanced 20k ECG subset."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def resolve_image(project_root: Path, image_value: str) -> str:
    p = Path(str(image_value))
    if p.is_absolute():
        return str(p)
    return str((project_root / p).resolve())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--source-manifest", default="external_data/ecg_images_hq_balanced20k/manifest.csv")
    parser.add_argument("--split-manifest", default="modeling/outputs/manifests/clinical_ecg_matched_manifest.csv")
    parser.add_argument("--out", default="modeling/outputs/manifests/ecg_image_manifest_hq_balanced20k.csv")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    source_path = Path(args.source_manifest)
    if not source_path.is_absolute():
        source_path = project_root / source_path
    split_path = Path(args.split_manifest)
    if not split_path.is_absolute():
        split_path = project_root / split_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = project_root / out_path

    df = pd.read_csv(source_path, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")

    split_cols = ["eid", "split", "AF_5y", "IHD_5y", "eligible_AF_5y", "eligible_IHD_5y"]
    split_df = pd.read_csv(split_path, usecols=[c for c in split_cols if c in pd.read_csv(split_path, nrows=0).columns], low_memory=False)
    split_df["eid"] = pd.to_numeric(split_df["eid"], errors="coerce").astype("Int64")
    keep_from_split = [c for c in split_df.columns if c not in df.columns or c == "eid"]
    df = df.merge(split_df[keep_from_split], on="eid", how="left")

    if "split" not in df.columns or df["split"].isna().any():
        missing = int(df["split"].isna().sum()) if "split" in df.columns else len(df)
        raise RuntimeError(f"{missing} HQ ECG rows could not be assigned to an eid split")

    df["image"] = df["image"].map(lambda x: resolve_image(project_root, x))
    exists = df["image"].map(lambda x: Path(x).exists())
    if not bool(exists.all()):
        raise RuntimeError(f"{int((~exists).sum())} HQ ECG image paths do not exist")

    if "is_disease_sample" in df.columns:
        df["is_positive_task_sample"] = pd.to_numeric(df["is_disease_sample"], errors="coerce").fillna(0).astype(int)
    else:
        af = pd.to_numeric(df.get("AF", 0), errors="coerce").fillna(0)
        ihd = pd.to_numeric(df.get("IHD", 0), errors="coerce").fillna(0)
        df["is_positive_task_sample"] = ((af == 1) | (ihd == 1)).astype(int)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(
        "[hq-manifest] wrote",
        out_path,
        "rows=",
        len(df),
        "eids=",
        df["eid"].nunique(),
        "splits=",
        df["split"].value_counts().to_dict(),
        "positive_rows=",
        int(df["is_positive_task_sample"].sum()),
    )


if __name__ == "__main__":
    main()
