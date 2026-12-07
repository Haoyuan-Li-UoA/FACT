#!/usr/bin/env python3
"""Rebuild the auditable numerical inputs for the Experiments Setup supplement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
PAPER_ROOT = ROOT / "ecg-af-prognosis-AAAI-2027"
OUT_DIR = PAPER_ROOT / "experiments/results/setup_supplement"
N_BOOTSTRAP = 2_000
SEED = 20_260_727


def percentile_interval(values: list[float]) -> list[float]:
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def stratified_bootstrap(y: np.ndarray, score: np.ndarray, seed: int) -> dict:
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    aurocs: list[float] = []
    auprcs: list[float] = []
    for _ in range(N_BOOTSTRAP):
        index = np.concatenate(
            [
                rng.choice(positive, len(positive), replace=True),
                rng.choice(negative, len(negative), replace=True),
            ]
        )
        aurocs.append(float(roc_auc_score(y[index], score[index])))
        auprcs.append(float(average_precision_score(y[index], score[index])))
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "auroc": float(roc_auc_score(y, score)),
        "auroc_95ci": percentile_interval(aurocs),
        "auprc": float(average_precision_score(y, score)),
        "auprc_95ci": percentile_interval(auprcs),
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_type": "patient-level stratified percentile bootstrap",
        "seed": seed,
    }


def ukb_delta_summary() -> dict:
    path = ROOT / "ukb_clincial_data_clean/ukb_full_disease_cohort.csv"
    frame = pd.read_csv(
        path,
        usecols=["eid", "ECG_Date", "UKB_Assessment_Date"],
        low_memory=False,
    )
    ecg_date = pd.to_datetime(frame["ECG_Date"], errors="coerce")
    assessment_date = pd.to_datetime(frame["UKB_Assessment_Date"], errors="coerce")
    delta_days = (ecg_date - assessment_date).dt.total_seconds() / 86_400
    delta_years = (delta_days / 365.25).dropna()
    return {
        "definition": "(ECG_Date - UKB_Assessment_Date) / 365.25 days",
        "source": str(path.relative_to(ROOT)),
        "n_valid": int(len(delta_years)),
        "n_unique_eid": int(frame.loc[delta_years.index, "eid"].nunique()),
        "median_years": float(delta_years.median()),
        "q1_years": float(delta_years.quantile(0.25)),
        "q3_years": float(delta_years.quantile(0.75)),
        "minimum_years": float(delta_years.min()),
        "maximum_years": float(delta_years.max()),
        "zero_days_n": int((delta_days == 0).sum()),
        "zero_days_fraction": float((delta_days.dropna() == 0).mean()),
        "nonnegative_n": int((delta_years >= 0).sum()),
        "nonnegative_fraction": float((delta_years >= 0).mean()),
        "negative_n": int((delta_years < 0).sum()),
    }


def t3_intervals() -> dict:
    prediction_dir = (
        PAPER_ROOT
        / "experiments/results/comparison_predictions/individual_complete"
    )
    files = {
        "clinical": prediction_dir
        / "13_UKB_T3_IHD_death_5y_clinical_Clinical_Set-MAE_time-anchor_predictions.csv",
        "ecg": prediction_dir
        / "14_UKB_T3_IHD_death_5y_ecg_CODE15pretrain_UKBfinetune_predictions.csv",
        "fusion": prediction_dir
        / "15_UKB_T3_IHD_death_5y_fusion_logit_blend_beta0.35_predictions.csv",
    }
    results = {}
    for offset, (modality, path) in enumerate(files.items()):
        frame = pd.read_csv(path)
        results[modality] = {
            "source": str(path.relative_to(ROOT)),
            **stratified_bootstrap(
                frame["label"].to_numpy(dtype=int),
                frame["score"].to_numpy(dtype=float),
                SEED + offset,
            ),
        }
    return results


def clinical_feature_availability() -> dict:
    preprocessor_path = (
        ROOT
        / "modeling/outputs/models/"
        "clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute/"
        "preprocessor.json"
    )
    preprocessor = json.loads(preprocessor_path.read_text(encoding="utf-8"))
    ukb_features = list(preprocessor["feature_columns"])
    community_path = ROOT / "community_data_clean/clinical_features.csv"
    community_features = [
        column
        for column in pd.read_csv(community_path, nrows=0).columns
        if column != "ecg_id"
    ]
    ukb_set = set(ukb_features)
    community_set = set(community_features)
    union = sorted(ukb_set | community_set)
    table = pd.DataFrame(
        {
            "feature": union,
            "available_in_ukb_setmae": [feature in ukb_set for feature in union],
            "available_in_chengdu_clean": [
                feature in community_set for feature in union
            ],
        }
    )
    table["availability"] = np.select(
        [
            table["available_in_ukb_setmae"]
            & table["available_in_chengdu_clean"],
            table["available_in_ukb_setmae"],
        ],
        ["intersection", "ukb_only"],
        default="chengdu_only",
    )
    table.to_csv(OUT_DIR / "clinical_feature_availability.csv", index=False)
    return {
        "ukb_setmae_input_features": len(ukb_features),
        "ukb_numeric_features": len(preprocessor["numeric_columns"]),
        "ukb_categorical_features": len(preprocessor["categorical_columns"]),
        "chengdu_clean_clinical_features": len(community_features),
        "intersection_n": len(ukb_set & community_set),
        "ukb_only_n": len(ukb_set - community_set),
        "chengdu_only_n": len(community_set - ukb_set),
        "intersection": sorted(ukb_set & community_set),
        "chengdu_only": sorted(community_set - ukb_set),
        "availability_csv": str(
            (
                OUT_DIR / "clinical_feature_availability.csv"
            ).relative_to(ROOT)
        ),
    }


def rendering_inventory() -> dict:
    renderer_path = ROOT / "pipeline/step3_ecg_image_gen.py"
    manifest_path = ROOT / "external_data/ecg_images/manifest.csv"
    manifest = pd.read_csv(manifest_path, low_memory=False)
    manifest["file_present"] = manifest["image"].astype(str).map(
        lambda value: Path(value).exists()
    )
    rows = []
    for style, group in manifest.groupby("style", sort=True):
        present = group[group["file_present"]]
        dimensions: dict[str, int] = {}
        for image_path in present["image"].dropna().astype(str):
            with Image.open(image_path) as image:
                key = f"{image.width}x{image.height}"
            dimensions[key] = dimensions.get(key, 0) + 1
        rows.append(
            {
                "style": int(style),
                "style_name": str(group["style_name"].dropna().iloc[0]),
                "layout": str(group["layout"].dropna().iloc[0]),
                "grid": str(group["grid"].dropna().iloc[0]),
                "manifest_rows": int(len(group)),
                "files_present": int(group["file_present"].sum()),
                "files_missing": int((~group["file_present"]).sum()),
                "gaussian_noise_std_min": float(
                    pd.to_numeric(
                        group["gaussian_noise_std"], errors="coerce"
                    ).min()
                ),
                "gaussian_noise_std_max": float(
                    pd.to_numeric(
                        group["gaussian_noise_std"], errors="coerce"
                    ).max()
                ),
                "observed_dimensions": dimensions,
            }
        )
    present_styles_per_eid = (
        manifest[manifest["file_present"]].groupby("eid")["style"].nunique()
    )
    script_sha256 = hashlib.sha256(renderer_path.read_bytes()).hexdigest()
    return {
        "renderer": str(renderer_path.relative_to(ROOT)),
        "renderer_sha256": script_sha256,
        "ecg_image_kit_version": "v1.0.0",
        "ecg_image_kit_commit": "27b90f56896c9fc78b05a83ca14844ea2637aa0b",
        "note": (
            "The active UKB renderer is the project-local pipeline script; "
            "the ecg-image-kit repository is present but is not the direct rendering entry point."
        ),
        "manifest": str(manifest_path),
        "manifest_rows": int(len(manifest)),
        "unique_eids": int(manifest["eid"].nunique()),
        "files_present": int(manifest["file_present"].sum()),
        "files_missing": int((~manifest["file_present"]).sum()),
        "eids_by_present_style_count": {
            str(int(key)): int(value)
            for key, value in present_styles_per_eid.value_counts()
            .sort_index()
            .items()
        },
        "styles": rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "audit_date": "2026-07-27",
        "ukb_delta": ukb_delta_summary(),
        "chengdu_delta": {
            "formal_cohort_n": 5_038,
            "status": "protocol-defined same-visit pairing; not independently timestamp-verifiable from the clean CSV release",
            "operational_value_years": 0.0,
            "source_note": (
                "The source workbooks retain 体检日期 and the cohort builder pairs "
                "the baseline clinical row with its baseline ECG image. The clean "
                "clinical/label CSVs omit a separate ECG timestamp."
            ),
        },
        "t3_bootstrap_intervals": t3_intervals(),
        "clinical_feature_availability": clinical_feature_availability(),
        "rendering_inventory": rendering_inventory(),
    }
    output_path = OUT_DIR / "setup_audit_results.json"
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output_path)


if __name__ == "__main__":
    main()
