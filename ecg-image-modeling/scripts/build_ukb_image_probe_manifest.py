#!/usr/bin/env python3
"""Build the UKB image-side linear-probe cohort manifest.

Mirrors the signal-side benchmark's sampling rule (train split, first N,
`ecg-signal-modeling/scripts/probe_all_models.py`) but restricted to eids that
currently have a rendered ECG image on disk under
`Peng_Thesis_external_data/ecg_images/`. Only a subset of the original
augmented image set survived disk cleanup, so this script reports the actual
achievable cohort size instead of assuming N=5000 is reachable.

Every eid uses the *same* rendering style (style 1: clean_red_grid_black_trace,
no synthetic noise/tint/report-header augmentation -- see style_name in
`ecg_image_manifest_balanced.csv`). This is not a preference, it's a
correctness requirement: an earlier "prefer style 1, else fall back to
2/3/4" version of this script found that style availability on disk is
severely label-correlated (100% of IHD-positive eids only had a style-1
render survive disk cleanup, vs ~31% of IHD-negative eids), so mixing
styles let every vision model -- including non-ECG-tuned raw CLIP -- shortcut
on rendering-style pixels (grid color/noise/tint) instead of ECG content,
producing spuriously high probe scores. Restricting to one fixed style
removes that shortcut at the cost of dropping eids that only survived in
other styles.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "external_data" / "ecg_images"
SIGNAL_MANIFEST = ROOT / "ecg-signal-modeling" / "outputs" / "manifests" / "ukb_signal_tasks.csv"
HC_PATH = ROOT / "ecg-signal-modeling" / "outputs" / "features" / "ukb" / "handcrafted_curated.csv"
OUT_DIR = ROOT / "ecg-image-modeling" / "outputs" / "manifests"

FNAME_RE = re.compile(r"^(\d+)_(\d+)_([^_]+)_s(\d+)(_harddeg)?\.jpg$")
CANONICAL_STYLE = 1  # clean_red_grid_black_trace: zero noise/tint, no report header


def scan_disk_images() -> pd.DataFrame:
    rows = []
    for f in IMAGE_DIR.glob("*.jpg"):
        m = FNAME_RE.match(f.name)
        if not m:
            continue
        eid, date, layout, style, harddeg = m.groups()
        rows.append(
            dict(
                eid=int(eid),
                date=date,
                layout=layout,
                style=int(style),
                harddeg=bool(harddeg),
                image=str(f),
            )
        )
    return pd.DataFrame(rows)


def pick_canonical(disk_df: pd.DataFrame) -> pd.DataFrame:
    df = disk_df[(disk_df["style"] == CANONICAL_STYLE) & (~disk_df["harddeg"])].copy()
    df = df.drop_duplicates("eid", keep="first")
    return df[["eid", "image", "layout", "style", "harddeg"]].reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-probe", type=int, default=5000)
    p.add_argument("--out", type=Path, default=OUT_DIR / "ukb_image_probe_cohort.csv")
    args = p.parse_args()

    disk_df = scan_disk_images()
    print(f"[disk] {len(disk_df)} image files, {disk_df['eid'].nunique()} unique eids")

    canon = pick_canonical(disk_df)
    print(f"[canonical] {len(canon)} eids with one selected image "
          f"(style dist: {canon['style'].value_counts().to_dict()}, "
          f"harddeg fallback: {int(canon['harddeg'].sum())})")

    signal = pd.read_csv(SIGNAL_MANIFEST, low_memory=False).drop_duplicates("eid", keep="first")
    hc = pd.read_csv(HC_PATH, low_memory=False)[["eid"]]

    train = signal[signal["split"] == "train"].reset_index(drop=True)
    print(f"[signal train split] {len(train)} eids")

    merged = train.merge(hc, on="eid", how="inner")
    print(f"[+ handcrafted features] {len(merged)} eids")

    merged = merged.merge(canon, on="eid", how="inner")
    print(f"[+ has disk image] {len(merged)} eids  <-- achievable cohort ceiling")

    n_use = min(args.n_probe, len(merged))
    if n_use < args.n_probe:
        print(f"[WARN] requested n_probe={args.n_probe} but only {len(merged)} eids "
              f"have images; using all {n_use}. Image-side R^2/AUROC will be computed "
              f"on a smaller, less powered sample than the signal-side benchmark (N={args.n_probe}).")
    out = merged.head(n_use)[["eid", "image", "split", "AF", "IHD", "AF_5y", "IHD_5y",
                               "eligible_AF_5y", "eligible_IHD_5y", "layout", "style", "harddeg"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[saved] {args.out}  rows={len(out)}")
    print(f"[labels] AF positives={int(out['AF'].sum())}  IHD positives={int(out['IHD'].sum())}")


if __name__ == "__main__":
    main()
