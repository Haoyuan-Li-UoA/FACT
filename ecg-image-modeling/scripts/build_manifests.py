#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.config import load_config, resolve_path
from modeling.ecdd.features import is_leakage_column
from modeling.ecdd.labels import add_horizon_labels, assign_splits
from modeling.ecdd.manifest import add_split, build_ecg_image_manifest, normalize_eid, read_csv


def replace_clean_features_with_raw(
    df: pd.DataFrame,
    raw_features: pd.DataFrame | None,
    keep_cols: list[str],
    diseases: list[str],
) -> pd.DataFrame:
    if raw_features is None:
        return df
    keep = [c for c in keep_cols if c in df.columns]
    base = df[keep].drop_duplicates("eid")
    raw = raw_features.drop(columns=[c for c in keep if c != "eid" and c in raw_features.columns], errors="ignore")
    raw = raw[[c for c in raw.columns if c == "eid" or not is_leakage_column(c, diseases=diseases)]]
    return base.merge(raw, on="eid", how="left")


def keep_image_metadata_only(
    image_manifest: pd.DataFrame,
    clinical_tables: list[pd.DataFrame],
    raw_features: pd.DataFrame | None,
    diseases: list[str],
) -> pd.DataFrame:
    """Remove stale clinical columns embedded in older ECG image manifests."""
    image_metadata_cols = {
        "eid",
        "xml_stem",
        "xml",
        "xml_path",
        "image",
        "image_path",
        "layout",
        "style",
        "style_name",
        "status",
        "grid",
        "gaussian_noise_std",
        "rotation_deg",
        "warm_tint",
        "blur_radius",
        "paper_fade",
        "scan_streaks",
        "paper_creases",
        "camera_shadow",
        "photocopy_gray",
        "report_header",
        "strong_yellow",
        "paper_orientation",
    }
    clinical_cols: set[str] = set()
    for table in clinical_tables:
        clinical_cols.update(table.columns)
    if raw_features is not None:
        clinical_cols.update(raw_features.columns)
    keep = [c for c in image_manifest.columns if c in image_metadata_cols]
    return image_manifest[keep].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ECDD model manifests and master eid splits.")
    parser.add_argument("--config", default=str(ROOT / "modeling/configs/default.yaml"))
    parser.add_argument(
        "--allow-missing-images",
        action="store_true",
        help="Build clinical manifests even if the ECG image manifest is not ready yet.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    inputs = cfg["inputs"]
    outputs = cfg["outputs"]
    task = cfg["task"]
    split_cfg = cfg["split"]
    sampling = cfg["ecg_sampling"]

    out_dir = resolve_path(project_root, outputs["manifest_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ecg_clinical_path = resolve_path(project_root, inputs["ecg_clinical_csv"])
    full_clinical_path = resolve_path(project_root, inputs["full_clinical_csv"])
    raw_clinical_features_path = resolve_path(project_root, inputs["raw_clinical_features_csv"]) if inputs.get("raw_clinical_features_csv") else None
    image_manifest_path = resolve_path(project_root, inputs["ecg_image_manifest"])

    print(f"[manifests] reading ECG clinical: {ecg_clinical_path}")
    ecg_clinical = normalize_eid(read_csv(ecg_clinical_path))
    print(f"[manifests] reading full clinical: {full_clinical_path}")
    full_clinical = normalize_eid(read_csv(full_clinical_path))
    raw_features = None
    if raw_clinical_features_path is not None:
        print(f"[manifests] reading raw clinical features: {raw_clinical_features_path}")
        raw_features = normalize_eid(read_csv(raw_clinical_features_path))
    image_manifest = None
    if image_manifest_path.exists():
        print(f"[manifests] reading ECG image manifest: {image_manifest_path}")
        image_manifest = normalize_eid(read_csv(image_manifest_path))
    elif not args.allow_missing_images:
        raise FileNotFoundError(
            f"Missing ECG image manifest: {image_manifest_path}. "
            "Use --allow-missing-images to build clinical manifests first."
        )
    else:
        print(f"[manifests] ECG image manifest not ready; skipping ECG/multimodal manifests: {image_manifest_path}")

    diseases = list(task["diseases"])
    horizon = int(task["horizon_years"])
    strict_incident = bool(task.get("strict_incident", True))
    ecg_clinical = add_horizon_labels(ecg_clinical, diseases, horizon, strict_incident)
    full_clinical = add_horizon_labels(full_clinical, diseases, horizon, strict_incident)
    if image_manifest is not None:
        image_manifest = keep_image_metadata_only(
            image_manifest=image_manifest,
            clinical_tables=[ecg_clinical, full_clinical],
            raw_features=raw_features,
            diseases=diseases,
        )

    horizon_cols = [f"{d}_{horizon}y" for d in diseases]
    eligible_cols = [f"eligible_{d}_{horizon}y" for d in diseases]
    ever_cols = [d for d in diseases if d in ecg_clinical.columns]
    split_cols = list(dict.fromkeys(split_cfg["stratify_columns"]))

    # Master split is defined on ECG eids first. This is the anchor for all
    # ECG-only and multimodal experiments.
    split_source_cols = ["eid"] + [c for c in split_cols if c in ecg_clinical.columns]
    split_source = ecg_clinical[split_source_cols].drop_duplicates("eid")
    master_split = assign_splits(
        split_source,
        stratify_columns=[c for c in split_cols if c in split_source.columns],
        train_frac=float(split_cfg["train"]),
        val_frac=float(split_cfg["val"]),
        test_frac=float(split_cfg["test"]),
        seed=int(split_cfg["seed"]),
    )

    # Add labels from ECG cohort into master split for auditing.
    master_cols = ["eid", "split"] + [c for c in horizon_cols + eligible_cols + ever_cols if c in ecg_clinical.columns]
    master_split = master_split[["eid", "split"]].merge(
        ecg_clinical[[c for c in master_cols if c != "split"]].drop_duplicates("eid"),
        on="eid",
        how="left",
    )
    master_split.to_csv(out_dir / "master_eid_split.csv", index=False)

    clinical_ecg = add_split(ecg_clinical, master_split)
    clinical_keep_cols = list(dict.fromkeys(
        ["eid", "split", "ECG_Date", "UKB_Assessment_Date"]
        + horizon_cols
        + eligible_cols
        + ever_cols
        + ["years_to_AF", "years_to_IHD"]
    ))
    clinical_ecg = replace_clean_features_with_raw(clinical_ecg, raw_features, clinical_keep_cols, diseases)
    clinical_ecg.to_csv(out_dir / "clinical_ecg_matched_manifest.csv", index=False)

    # Clinical full manifest:
    # - ECG eids inherit the ECG master split.
    # - non-ECG eids are assigned a separate split by full-clinical labels.
    ecg_eids = set(master_split["eid"].astype(int))
    full = full_clinical.copy()
    full["_is_ecg_cohort"] = full["eid"].astype(int).isin(ecg_eids)
    full_ecg = full[full["_is_ecg_cohort"]].drop(columns=["_is_ecg_cohort"]).merge(
        master_split[["eid", "split"]], on="eid", how="inner"
    )
    non_ecg = full[~full["_is_ecg_cohort"]].drop(columns=["_is_ecg_cohort"])
    non_ecg_split_source = non_ecg[["eid"] + [c for c in split_cols if c in non_ecg.columns]].drop_duplicates("eid")
    non_ecg_split = assign_splits(
        non_ecg_split_source,
        stratify_columns=[c for c in split_cols if c in non_ecg_split_source.columns],
        train_frac=float(split_cfg["train"]),
        val_frac=float(split_cfg["val"]),
        test_frac=float(split_cfg["test"]),
        seed=int(split_cfg["seed"]) + 17,
    )
    non_ecg = non_ecg.merge(non_ecg_split[["eid", "split"]], on="eid", how="inner")
    clinical_full = pd.concat([full_ecg, non_ecg], ignore_index=True)
    clinical_full = replace_clean_features_with_raw(clinical_full, raw_features, clinical_keep_cols, diseases)
    clinical_full.to_csv(out_dir / "clinical_full_manifest.csv", index=False)

    label_cols = list(dict.fromkeys(horizon_cols + eligible_cols + ever_cols + ["years_to_AF", "years_to_IHD"]))
    if image_manifest is not None:
        image_split_source = master_split[["eid", "split"] + [c for c in label_cols if c in master_split.columns]]
        ecg_images = build_ecg_image_manifest(
            image_manifest=image_manifest,
            split_df=image_split_source,
            label_cols=[c for c in label_cols if c in image_split_source.columns],
            expected_styles=[int(s) for s in sampling["expected_styles"]],
            positive_if_any=list(sampling["positive_if_any"]),
            train_balance_pos_frac=sampling.get("train_balance_pos_frac"),
            seed=int(split_cfg["seed"]),
        )
        ecg_images.to_csv(out_dir / "ecg_image_manifest_balanced.csv", index=False)

        multimodal = ecg_images.merge(
            clinical_ecg.drop(columns=[c for c in ["split"] if c in clinical_ecg.columns]),
            on="eid",
            how="left",
            suffixes=("", "_clinical"),
        )
        multimodal.to_csv(out_dir / "multimodal_manifest.csv", index=False)
    else:
        ecg_images = pd.DataFrame()
        multimodal = pd.DataFrame()

    summary = {
        "horizon_years": horizon,
        "strict_incident": strict_incident,
        "master_split_rows": int(len(master_split)),
        "clinical_ecg_rows": int(len(clinical_ecg)),
        "clinical_full_rows": int(len(clinical_full)),
        "ecg_image_rows": int(len(ecg_images)),
        "multimodal_rows": int(len(multimodal)),
        "split_counts": master_split["split"].value_counts().to_dict(),
        "ecg_image_split_counts": ecg_images["split"].value_counts().to_dict() if "split" in ecg_images else {},
    }
    for col in horizon_cols:
        if col in master_split.columns:
            summary[f"master_{col}_positive"] = int(pd.to_numeric(master_split[col], errors="coerce").fillna(0).sum())
        if col in clinical_full.columns:
            summary[f"clinical_full_{col}_positive"] = int(pd.to_numeric(clinical_full[col], errors="coerce").fillna(0).sum())
    (out_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[manifests] wrote: {out_dir}")


if __name__ == "__main__":
    main()
