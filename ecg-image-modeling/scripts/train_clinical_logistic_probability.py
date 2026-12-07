#!/usr/bin/env python3
"""Traditional clinical-variable logistic regression baseline.

This intentionally avoids Set-MAE/transformer encoders. It trains one
task-wise logistic regression model directly from raw clinical variables and
emits the same prediction CSV schema used by the score-fusion scripts.
"""
from __future__ import annotations

import argparse
import json
import math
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


TASKS = [
    ("AF", "prevalent"),
    ("AF", "incident"),
    ("IHD", "prevalent"),
    ("IHD", "incident"),
]


def safe_metric(y, score, kind: str) -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    if kind == "pr":
        return float(average_precision_score(y, score))
    if kind == "brier":
        return float(brier_score_loss(y, score))
    raise ValueError(kind)


def add_future_ever_targets(df: pd.DataFrame, diseases: list[str]) -> pd.DataFrame:
    out = df.copy()
    for disease in diseases:
        y = pd.to_numeric(out[f"years_to_{disease}"], errors="coerce")
        prev = y.notna() & (y <= 0)
        inc = y.notna() & (y > 0)
        out[f"{disease}_prevalent_label"] = prev.astype(int)
        out[f"{disease}_incident_label"] = inc.astype(int)
        out[f"{disease}_incident_eligible"] = (~prev).astype(bool)
    return out


def make_preprocessor(df: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical_features = [c for c in features if c not in numeric_features]
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
                    ]
                ),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers=transformers, sparse_threshold=0.3)


def eval_split(df: pd.DataFrame, scores: dict[str, np.ndarray], split: str) -> dict[str, float]:
    part = df[df["split"] == split].copy()
    metrics: dict[str, float] = {}
    for disease, task in TASKS:
        key = f"{disease}_{task}"
        if task == "incident":
            part_task = part[part[f"{disease}_incident_eligible"]].copy()
        else:
            part_task = part
        idx = part_task.index.to_numpy()
        y = part_task[f"{key}_label"].to_numpy(int)
        score = scores[key][idx]
        metrics[f"{key}_auroc"] = safe_metric(y, score, "roc")
        metrics[f"{key}_auprc"] = safe_metric(y, score, "pr")
        metrics[f"{key}_brier"] = safe_metric(y, score, "brier")
        metrics[f"{key}_positive_rate"] = float(y.mean()) if len(y) else float("nan")
        metrics[f"{key}_n_eids"] = int(len(part_task))
    vals = [metrics.get(f"{d}_{t}_auroc", float("nan")) for d, t in TASKS]
    metrics["mean_task_auroc"] = float(np.nanmean(vals))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="modeling/outputs/manifests/clinical_ecg_matched_manifest.csv")
    parser.add_argument("--out-tag", default="clinical_logistic_rawvars_ecg_matched")
    parser.add_argument("--metric-dir", default="modeling/outputs/metrics")
    parser.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    parser.add_argument("--model-dir", default="modeling/outputs/models")
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--c-grid", default="0.003,0.01,0.03,0.1,0.3,1,3,10")
    args = parser.parse_args()

    df = pd.read_csv(args.manifest, low_memory=False).reset_index(drop=True)
    df = add_future_ever_targets(df, ["AF", "IHD"])
    features = clinical_feature_columns(df, diseases=["AF", "IHD"])
    train_base = df["split"].eq("train")
    val_base = df["split"].eq("val")

    preprocessor = make_preprocessor(df, features)
    preprocessor.fit(df.loc[train_base, features])
    x_all = preprocessor.transform(df[features])
    c_grid = [float(x) for x in args.c_grid.split(",") if x.strip()]
    scores: dict[str, np.ndarray] = {}
    selected: dict[str, dict] = {
        "features": {
            "n_features_before_encoding": int(len(features)),
            "numeric_features": int(sum(pd.api.types.is_numeric_dtype(df[c]) for c in features)),
            "categorical_features": int(sum(not pd.api.types.is_numeric_dtype(df[c]) for c in features)),
        }
    }

    for disease, task in TASKS:
        key = f"{disease}_{task}"
        if task == "incident":
            train_mask = train_base & df[f"{disease}_incident_eligible"]
            val_mask = val_base & df[f"{disease}_incident_eligible"]
        else:
            train_mask = train_base
            val_mask = val_base
        y_train = df.loc[train_mask, f"{key}_label"].to_numpy(int)
        y_val = df.loc[val_mask, f"{key}_label"].to_numpy(int)
        if len(np.unique(y_train)) < 2:
            raise RuntimeError(f"{key} has only one class in train split")
        best = None
        best_auc = -math.inf
        for c in c_grid:
            clf = LogisticRegression(
                C=c,
                class_weight="balanced" if args.class_weight == "balanced" else None,
                solver="lbfgs",
                max_iter=3000,
                n_jobs=1,
            )
            clf.fit(x_all[train_mask.to_numpy()], y_train)
            val_score = clf.predict_proba(x_all[val_mask.to_numpy()])[:, 1]
            auc = safe_metric(y_val, val_score, "roc")
            if np.isfinite(auc) and auc > best_auc:
                best_auc = auc
                best = clf
                selected[key] = {"C": float(c), "val_auroc": float(auc), "train_n": int(train_mask.sum())}
        assert best is not None
        scores[key] = best.predict_proba(x_all)[:, 1]

    metrics = {
        "source": vars(args) | {
            "manifest": str(args.manifest),
            "n_rows": int(len(df)),
            "n_eids": int(df["eid"].nunique()),
            "selected": selected,
        },
        "train": eval_split(df, scores, "train"),
        "val": eval_split(df, scores, "val"),
        "test": eval_split(df, scores, "test"),
    }

    pred = df[["eid", "split"]].copy()
    for disease, task in TASKS:
        key = f"{disease}_{task}"
        pred[f"{key}_label"] = df[f"{key}_label"].astype(int)
        pred[f"{key}_score"] = scores[key]

    metric_path = Path(args.metric_dir) / f"{args.out_tag}_metrics.json"
    pred_path = Path(args.prediction_dir) / f"{args.out_tag}_predictions.csv"
    model_path = Path(args.model_dir) / args.out_tag
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.mkdir(parents=True, exist_ok=True)
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred.to_csv(pred_path, index=False)
    (model_path / "feature_columns.json").write_text(json.dumps(features, indent=2), encoding="utf-8")
    print(json.dumps(metrics["test"], indent=2))
    print(f"[clinical-logistic] wrote {metric_path}")
    print(f"[clinical-logistic] wrote {pred_path}")


if __name__ == "__main__":
    main()
