#!/usr/bin/env python3
"""UKB-trained common-feature LR baseline with frozen community inference.

Hyperparameters are selected on the UKB validation split only.  The final
pipeline is fit on UKB train+validation, serialized, and then applied once to
the full eligible community cohort.  Community outcomes never enter fit,
checkpoint selection, feature selection, or threshold selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
UKB = ROOT / "ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv"
SPLIT = ROOT / "ecg-image-modeling/outputs/manifests/master_eid_split.csv"
COMMUNITY_CLINICAL = ROOT / "community_data_clean/clinical_features.csv"
COMMUNITY_LABELS = ROOT / "community_data_clean/community_clean_three_labels.csv"
COMMUNITY_MANIFEST = ROOT / "community_data_clean/cohort_manifest_with_three_labels.csv"

FEATURES = [
    "sex", "age", "bmi", "sbp", "dbp", "hb", "leukocyte", "plateletcount",
    "hdl", "ldl", "totalcholesterol", "triglycerides", "albumin", "creatinine",
    "alanine_aminotransferase", "ast", "totalbilirubin", "conjugatedbilirubin",
    "glu", "bloodurea", "drinking", "smoking",
]
CS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]


def make_pipeline(c_value: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=20260716,
                ),
            ),
        ]
    )


def numeric_features(frame: pd.DataFrame) -> np.ndarray:
    return frame[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], score[idx]))
    if not values:
        return float("nan"), float("nan"), 0
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), len(values)


def evaluate(frame: pd.DataFrame, label_col: str, n_boot: int, seed: int) -> dict:
    y = frame[label_col].astype(int).to_numpy()
    score = frame["score"].astype(float).to_numpy()
    valid = len(np.unique(y)) == 2
    lo, hi, successful = bootstrap_ci(y, score, n_boot, seed) if valid else (float("nan"), float("nan"), 0)
    return {
        "n": int(len(frame)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "auroc": float(roc_auc_score(y, score)) if valid else float("nan"),
        "auroc_ci_low": lo,
        "auroc_ci_high": hi,
        "auprc": float(average_precision_score(y, score)) if valid else float("nan"),
        "bootstrap_successful": successful,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["prevalent", "incident"], required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/common_feature_lr",
    )
    args = parser.parse_args()

    ukb = pd.read_csv(UKB, low_memory=False)
    split = pd.read_csv(SPLIT)
    ukb = split[["eid", "split"]].merge(ukb, on="eid", how="left", validate="one_to_one")
    years = pd.to_numeric(ukb["years_to_IHD"], errors="coerce")
    prevalent = years.notna() & years.le(0)
    if args.task == "prevalent":
        ukb["label"] = prevalent.astype(int)
        ukb_eligible = pd.Series(True, index=ukb.index)
        community_label = "prevalent_label"
    else:
        ukb["label"] = (years.notna() & years.gt(0) & years.le(5)).astype(int)
        ukb_eligible = ~prevalent
        community_label = "incident_label"
    ukb = ukb[ukb_eligible].copy()

    train = ukb[ukb["split"].eq("train")].copy()
    val = ukb[ukb["split"].eq("val")].copy()
    test = ukb[ukb["split"].eq("test")].copy()
    x_train, y_train = numeric_features(train), train["label"].to_numpy(int)
    x_val, y_val = numeric_features(val), val["label"].to_numpy(int)
    x_test, y_test = numeric_features(test), test["label"].to_numpy(int)

    val_grid = []
    best_c, best_auc = None, -np.inf
    for c_value in CS:
        candidate = make_pipeline(c_value)
        candidate.fit(x_train, y_train)
        auc = roc_auc_score(y_val, candidate.predict_proba(x_val)[:, 1])
        val_grid.append({"C": c_value, "val_auroc": float(auc)})
        if auc > best_auc:
            best_c, best_auc = c_value, auc

    frozen = make_pipeline(float(best_c))
    frozen.fit(np.vstack([x_train, x_val]), np.concatenate([y_train, y_val]))
    test = test[["eid", "label"]].copy()
    test["score"] = frozen.predict_proba(x_test)[:, 1]

    comm_clin = pd.read_csv(COMMUNITY_CLINICAL)
    comm_labels = pd.read_csv(COMMUNITY_LABELS)
    layout = pd.read_csv(COMMUNITY_MANIFEST, usecols=["ecg_id", "layout_flag"]).drop_duplicates("ecg_id")
    # Restrict before deduplication so repeated Shangjin visits cannot affect
    # the XHG/XJH external cohort.
    comm_clin = comm_clin[comm_clin["ecg_id"].isin(set(comm_labels["ecg_id"]))].drop_duplicates("ecg_id")
    community = comm_labels.merge(comm_clin, on="ecg_id", how="left", validate="one_to_one")
    if "layout_flag" not in community.columns:
        community = community.merge(layout, on="ecg_id", how="left", validate="one_to_one")
    community = community[community[community_label].notna()].copy()
    if args.task == "incident":
        community = community[community["prevalent_label"].fillna(0).eq(0)].copy()
    community["score"] = frozen.predict_proba(numeric_features(community))[:, 1]

    standard = community[community["layout_flag"].eq("standard")].copy()
    result = {
        "protocol": {
            "features": FEATURES,
            "hyperparameter_selection": "UKB validation AUROC only",
            "final_fit": "UKB train+validation only",
            "community_fit_calls": 0,
            "community_score_or_outcome_based_filtering": False,
            "community_primary": "all eligible XHG/XJH subjects",
            "community_sensitivity": "layout_flag == standard, defined before inference",
        },
        "selected_C": float(best_c),
        "validation_grid": val_grid,
        "ukb_test": evaluate(test, "label", args.n_boot, args.seed),
        "community_all_eligible": evaluate(community, community_label, args.n_boot, args.seed + 1),
        "community_standard_layout": evaluate(standard, community_label, args.n_boot, args.seed + 2),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"common22_lr_{args.task}"
    joblib.dump(frozen, args.out_dir / f"{tag}_frozen.joblib")
    (args.out_dir / f"{tag}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(val_grid).to_csv(args.out_dir / f"{tag}_validation_grid.csv", index=False)
    community[["ecg_id", "layout_flag", "prevalent_label", "incident_label", "score"]].to_csv(
        args.out_dir / f"{tag}_community_predictions.csv", index=False
    )
    test.to_csv(args.out_dir / f"{tag}_ukb_test_predictions.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
