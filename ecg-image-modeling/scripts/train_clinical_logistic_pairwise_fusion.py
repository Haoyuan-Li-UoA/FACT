#!/usr/bin/env python3
"""Clinical-variable logistic baseline plus ECG-probability logistic refusion.

This implements the physician-requested statistical baseline:

1. Fit a logistic regression from raw clinical variables to disease probability.
2. Use an independently trained ECG model probability.
3. Refit a second logistic regression with only:
      [clinical_logistic_probability, ecg_probability]

Labels are rebuilt from years_to_AF / years_to_IHD. Incident tasks exclude
prevalent cases, matching the clinical interpretation of future-onset risk.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.features import clinical_feature_columns  # noqa: E402


DEFAULT_TASKS = [
    ("AF", "prevalent"),
    ("AF", "incident"),
    ("IHD", "prevalent"),
    ("IHD", "incident"),
]

TASKS = DEFAULT_TASKS


def read_audit_exclusions(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_labels(df: pd.DataFrame, disease: str, task: str) -> tuple[pd.Series, pd.Series]:
    years = pd.to_numeric(df[f"years_to_{disease}"], errors="coerce")
    prevalent = years.notna() & (years <= 0)
    incident = years.notna() & (years > 0)
    if task == "prevalent":
        return prevalent.astype(int), pd.Series(True, index=df.index)
    if task == "incident":
        return incident.astype(int), (~prevalent).astype(bool)
    raise ValueError(task)


def safe_metrics(y, score) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    out = {
        "positive_rate": float(y.mean()) if len(y) else float("nan"),
        "n_eids": int(len(y)),
        "brier": float(brier_score_loss(y, score)) if len(y) and len(np.unique(y)) > 1 else float("nan"),
    }
    if len(np.unique(y)) > 1:
        out["auroc"] = float(roc_auc_score(y, score))
        out["auprc"] = float(average_precision_score(y, score))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def build_preprocessor(df: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, min_frequency=20)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)]), categorical),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def fit_clinical_logistic(train_df: pd.DataFrame, features: list[str], y: pd.Series, class_weight: str):
    clf = Pipeline(
        [
            ("prep", build_preprocessor(train_df, features)),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced" if class_weight == "balanced" else None,
                    solver="liblinear",
                    penalty="l2",
                    max_iter=1000,
                    random_state=2026,
                ),
            ),
        ]
    )
    clf.fit(train_df[features], y.to_numpy(int))
    return clf


def fit_pairwise_logistic(x_train: np.ndarray, y_train: np.ndarray, class_weight: str):
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced" if class_weight == "balanced" else None,
        solver="lbfgs",
        max_iter=3000,
    )
    clf.fit(x_train, y_train.astype(int))
    return scaler, clf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="modeling/outputs/manifests/clinical_ecg_matched_manifest.csv")
    parser.add_argument("--ecg-pred", default="modeling/outputs/predictions/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv")
    parser.add_argument("--audit-exclude", default="modeling/outputs/audits/clinical_single_feature_flagged_features_test.txt")
    parser.add_argument("--out-tag", default="doctor_logistic_clinical_ecg_pairwise")
    parser.add_argument("--metric-dir", default="modeling/outputs/metrics")
    parser.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="none")
    parser.add_argument("--pairwise-transform", choices=["prob", "logit", "both"], default="logit")
    parser.add_argument("--train-split", choices=["train", "train_val"], default="train")
    parser.add_argument("--task-mode", choices=["all", "incident", "prevalent"], default="all")
    args = parser.parse_args()

    global TASKS
    if args.task_mode == "incident":
        TASKS = [("AF", "incident"), ("IHD", "incident")]
    elif args.task_mode == "prevalent":
        TASKS = [("AF", "prevalent"), ("IHD", "prevalent")]
    else:
        TASKS = DEFAULT_TASKS

    df = pd.read_csv(args.manifest, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    ecg = pd.read_csv(args.ecg_pred, low_memory=False)
    ecg["eid"] = pd.to_numeric(ecg["eid"], errors="coerce").astype("Int64")
    ecg_cols = ["eid"] + [f"{d}_{t}_score" for d, t in TASKS if f"{d}_{t}_score" in ecg.columns]
    ecg = ecg[ecg_cols].rename(columns={f"{d}_{t}_score": f"{d}_{t}_score_ecg" for d, t in TASKS})
    df = df.merge(ecg, on="eid", how="inner").dropna(subset=["split"]).copy()

    extra_exclude = read_audit_exclusions(Path(args.audit_exclude))
    features = clinical_feature_columns(df, diseases=("AF", "IHD"), extra_exclude=extra_exclude)
    # Do not let ECG model scores enter the first-stage clinical regression.
    features = [f for f in features if not f.endswith("_score_ecg")]

    metrics: dict[str, dict] = {
        "source": {
            **vars(args),
            "n_rows": int(len(df)),
            "n_eids": int(df["eid"].nunique()),
            "n_features": int(len(features)),
            "excluded_by_audit": extra_exclude,
        }
    }
    pred_by_split = {split: df.loc[df["split"].eq(split), ["eid", "split"]].copy() for split in ["train", "val", "test"]}

    for disease, task in TASKS:
        key = f"{disease}_{task}"
        y, eligible = make_labels(df, disease, task)
        score_col = f"{key}_score_ecg"
        if score_col not in df.columns:
            raise RuntimeError(f"Missing ECG score column: {score_col}")
        task_df = df.loc[eligible & df[score_col].notna()].copy()
        task_y = y.loc[task_df.index].astype(int)

        train_mask = task_df["split"].eq("train")
        if args.train_split == "train_val":
            train_mask = task_df["split"].isin(["train", "val"])
        train_df = task_df.loc[train_mask].copy()
        train_y = task_y.loc[train_df.index].astype(int)
        if train_y.nunique() < 2:
            raise RuntimeError(f"{key} has only one class after filtering")

        clinical_model = fit_clinical_logistic(train_df, features, train_y, args.class_weight)
        clinical_scores = pd.Series(clinical_model.predict_proba(task_df[features])[:, 1], index=task_df.index)
        ecg_scores = pd.to_numeric(task_df[score_col], errors="coerce")

        def pair_x(clin: np.ndarray, ecg_prob: np.ndarray) -> np.ndarray:
            raw = np.column_stack([clin, ecg_prob])
            if args.pairwise_transform == "prob":
                return raw
            if args.pairwise_transform == "logit":
                return logit(raw)
            return np.concatenate([raw, logit(raw)], axis=1)

        pair_train_x = pair_x(clinical_scores.loc[train_df.index].to_numpy(float), ecg_scores.loc[train_df.index].to_numpy(float))
        scaler, pair_clf = fit_pairwise_logistic(pair_train_x, train_y.to_numpy(int), args.class_weight)
        pair_scores = pd.Series(
            pair_clf.predict_proba(scaler.transform(pair_x(clinical_scores.to_numpy(float), ecg_scores.to_numpy(float))))[:, 1],
            index=task_df.index,
        )

        for split in ["train", "val", "test"]:
            idx = task_df.index[task_df["split"].eq(split)]
            yy = task_y.loc[idx].to_numpy(int)
            clinical_pred = clinical_scores.loc[idx].to_numpy(float)
            ecg_pred = ecg_scores.loc[idx].to_numpy(float)
            pair_pred = pair_scores.loc[idx].to_numpy(float)
            for prefix, score in [("clinical_logistic", clinical_pred), ("ecg", ecg_pred), ("pairwise_logistic", pair_pred)]:
                if split not in metrics:
                    metrics[split] = {}
                m = safe_metrics(yy, score)
                for mk, mv in m.items():
                    metrics[split][f"{key}_{prefix}_{mk}"] = mv
            out = pred_by_split[split]
            # Align by eid because incident excludes prevalent cases.
            tmp = pd.DataFrame(
                {
                    "eid": task_df.loc[idx, "eid"].astype("Int64").to_numpy(),
                    f"{key}_label": yy,
                    f"{key}_clinical_logistic_score": clinical_pred,
                    f"{key}_ecg_score": ecg_pred,
                    f"{key}_pairwise_logistic_score": pair_pred,
                }
            )
            pred_by_split[split] = out.merge(tmp, on="eid", how="left")

    for split in ["train", "val", "test"]:
        for prefix in ["clinical_logistic", "ecg", "pairwise_logistic"]:
            vals = [metrics[split].get(f"{d}_{t}_{prefix}_auroc", float("nan")) for d, t in TASKS]
            metrics[split][f"{prefix}_mean_task_auroc"] = float(np.nanmean(vals))

    metric_dir = Path(args.metric_dir)
    pred_dir = Path(args.prediction_dir)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_path = metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = pred_dir / f"{args.out_tag}_predictions.csv"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.concat([pred_by_split[s] for s in ["train", "val", "test"]], ignore_index=True).to_csv(pred_path, index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"[doctor-logistic] wrote {metric_path}")
    print(f"[doctor-logistic] wrote {pred_path}")


if __name__ == "__main__":
    main()
