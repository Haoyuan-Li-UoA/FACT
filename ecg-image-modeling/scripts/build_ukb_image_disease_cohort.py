#!/usr/bin/env python3
"""Build the UKB image cohort for AF/IHD prevalent disease linear probing.

Unlike ``build_ukb_image_probe_manifest.py`` (train-split-only, N-capped, for
the 17-feature R^2 probe), the disease probe needs train/val/test splits
(val for alpha selection, test for reporting) -- so this pulls every eid with
a surviving disk image across all three splits, no cap.

Restricted to a single fixed rendering style (see CANONICAL_STYLE) for the
same reason as the feature-probe manifest: style availability on disk turned
out to be severely label-correlated (100% of IHD-positive eids only survived
in style 1, vs ~31% of IHD-negative eids), which let every vision model --
including non-ECG-tuned raw CLIP -- shortcut on rendering-style pixels
instead of ECG content. One fixed style removes that shortcut.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "external_data" / "ecg_images"
SIGNAL_MANIFEST = ROOT / "ecg-signal-modeling" / "outputs" / "manifests" / "ukb_signal_tasks.csv"
OUT = ROOT / "ecg-image-modeling" / "outputs" / "manifests" / "ukb_image_disease_cohort.csv"

FNAME_RE = re.compile(r"^(\d+)_(\d+)_([^_]+)_s(\d+)(_harddeg)?\.jpg$")
CANONICAL_STYLE = 1


def scan_disk_images() -> pd.DataFrame:
    rows = []
    for f in IMAGE_DIR.glob("*.jpg"):
        m = FNAME_RE.match(f.name)
        if not m:
            continue
        eid, date, layout, style, harddeg = m.groups()
        rows.append(dict(eid=int(eid), style=int(style), harddeg=bool(harddeg), image=str(f)))
    return pd.DataFrame(rows)


def pick_canonical(disk_df: pd.DataFrame) -> pd.DataFrame:
    df = disk_df[(disk_df["style"] == CANONICAL_STYLE) & (~disk_df["harddeg"])].copy()
    df = df.drop_duplicates("eid", keep="first")
    return df[["eid", "image"]].reset_index(drop=True)


def main() -> None:
    disk_df = scan_disk_images()
    canon = pick_canonical(disk_df)
    print(f"[canonical] {len(canon)} eids with an image")

    signal = pd.read_csv(SIGNAL_MANIFEST, low_memory=False).drop_duplicates("eid", keep="first")
    merged = signal.merge(canon, on="eid", how="inner")
    print(f"[+ split/labels] {len(merged)} eids")
    print(merged["split"].value_counts())

    out = merged[["eid", "image", "split", "AF", "IHD"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"[saved] {OUT}  rows={len(out)}")
    for split in ["train", "val", "test"]:
        sub = out[out["split"] == split]
        print(f"  {split}: n={len(sub)}  AF+={int(sub['AF'].sum())}  IHD+={int(sub['IHD'].sum())}")


if __name__ == "__main__":
    main()
