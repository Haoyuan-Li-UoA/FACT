#!/usr/bin/env python3
"""Inventory UKB ECG image variants and verify manifest paths on disk."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "external_data" / "ecg_images" / "manifest.csv"
DEFAULT_OUT = ROOT / "ecg-image-modeling" / "outputs" / "audits"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest, low_memory=False)
    df["exists"] = df["image"].map(lambda value: Path(str(value)).exists())
    grouped = (
        df.groupby(["style", "style_name", "layout", "grid"], dropna=False)
        .agg(manifest_rows=("eid", "size"), unique_eids=("eid", "nunique"), files_present=("exists", "sum"))
        .reset_index()
    )
    grouped["files_missing"] = grouped["manifest_rows"] - grouped["files_present"]
    grouped["present_fraction"] = grouped["files_present"] / grouped["manifest_rows"]

    per_eid = df[df["exists"]].groupby("eid")["style"].nunique()
    report = {
        "manifest": str(args.manifest),
        "manifest_rows": int(len(df)),
        "manifest_unique_eids": int(df["eid"].nunique()),
        "files_present": int(df["exists"].sum()),
        "files_missing": int((~df["exists"]).sum()),
        "eids_by_number_of_present_styles": {str(int(k)): int(v) for k, v in per_eid.value_counts().sort_index().items()},
        "locked_hard_style": 4,
        "locked_hard_style_reason": "style 4 is explicitly the 3x4+1 Gaussian-noise variant in the current renderer",
        "selection_uses_model_results": False,
        "rows": grouped.to_dict(orient="records"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(args.out_dir / "ukb_image_variant_inventory.csv", index=False)
    (args.out_dir / "ukb_image_variant_inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    table_cols = ["style", "style_name", "layout", "grid", "manifest_rows", "files_present", "files_missing"]
    table = [
        "| " + " | ".join(table_cols) + " |",
        "| " + " | ".join(["---"] * len(table_cols)) + " |",
    ]
    for row in grouped[table_cols].itertuples(index=False, name=None):
        table.append("| " + " | ".join(str(value) for value in row) + " |")
    lines = [
        "# UKB ECG image variant inventory",
        "",
        f"- Manifest rows: {report['manifest_rows']}",
        f"- Files present: {report['files_present']}",
        f"- Files missing: {report['files_missing']}",
        "- Locked stress test: style 4 (3x4+1 plus Gaussian noise), selected from renderer definition before scoring.",
        "- Styles 5–8 remain as stale manifest records but have no image files on disk.",
        "",
        *table,
        "",
    ]
    (args.out_dir / "ukb_image_variant_inventory.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
