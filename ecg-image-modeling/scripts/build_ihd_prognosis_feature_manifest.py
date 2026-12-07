#!/usr/bin/env python3
"""Rebuild a small, dedicated image manifest + feature cache input for the
IHD-death prognosis cohort (n=1,137 per ukb_all/ihd_prognosis_stratified_split.csv).

The original full 55k-image pulse_patch_lowq feature cache (used for G1/G3
originally) was deleted for disk space; this cohort is tiny, so a dedicated
cache is cheap. One image per eid (the prognosis training pipeline uses
weighted sampling for class imbalance, not multi-style augmentation, so this
matches the original methodology, not a shortcut).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path("__FACT_ROOT__")
SPLIT_CSV = ROOT / "ukb_all/ihd_prognosis_stratified_split.csv"
BALANCED_MANIFEST = ROOT / "ecg-image-modeling/outputs/manifests/ecg_image_manifest_balanced.csv"
CLINICAL_MANIFEST = ROOT / "ecg-image-modeling/outputs/manifests/clinical_ecg_matched_manifest.csv"
IMAGE_DIR = ROOT / "external_data/ecg_images"
OUT = ROOT / "ecg-image-modeling/outputs/manifests/ihd_prognosis_cohort_manifest.csv"


def main() -> None:
    split_df = pd.read_csv(SPLIT_CSV)
    manifest = pd.read_csv(BALANCED_MANIFEST, usecols=["eid", "image", "style"], low_memory=False)
    manifest["eid"] = pd.to_numeric(manifest["eid"], errors="coerce")
    manifest["basename"] = manifest["image"].str.split("/").str[-1]
    manifest["exists"] = manifest["basename"].apply(lambda b: (IMAGE_DIR / b).exists())
    avail = manifest[manifest.exists].copy()

    sub = split_df.merge(avail, on="eid", how="inner")
    one_per_eid = sub.sort_values("style").drop_duplicates("eid", keep="first").copy()
    one_per_eid["image"] = one_per_eid["basename"].apply(lambda b: str(IMAGE_DIR / b))

    clin = pd.read_csv(CLINICAL_MANIFEST, usecols=["eid", "years_to_AF", "years_to_IHD"], low_memory=False)
    clin["eid"] = pd.to_numeric(clin["eid"], errors="coerce")
    out = one_per_eid.merge(clin, on="eid", how="left")
    out = out[["eid", "image", "ihd_prognosis_split", "IHD_ecg_prog_death_5y", "years_to_AF", "years_to_IHD"]].rename(
        columns={"ihd_prognosis_split": "split"}
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(out)} rows")
    print(out.groupby("split").agg(n=("eid", "size"), events=("IHD_ecg_prog_death_5y", "sum")))


if __name__ == "__main__":
    main()
