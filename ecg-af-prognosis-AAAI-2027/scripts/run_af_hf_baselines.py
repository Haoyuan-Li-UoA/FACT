#!/usr/bin/env python3
"""Run first-pass tabular baselines for AF-HF signal/image experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_groups(path: Path) -> Dict[str, List[str]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric_row(y_true: np.ndarray, y_prob: np.ndarray, split: str, model: str, n_features: int) -> dict:
    row = {
        "model": model,
        "split": split,
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true)),
        "positive_rate": float(np.mean(y_true)) if len(y_true) else np.nan,
        "n_features": int(n_features),
        "auroc": np.nan,
        "auprc": np.nan,
        "brier": np.nan,
    }
    if len(np.unique(y_true)) == 2:
        row["auroc"] = float(roc_auc_score(y_true, y_prob))
        row["auprc"] = float(average_precision_score(y_true, y_prob))
        row["brier"] = float(brier_score_loss(y_true, y_prob))
    return row


def valid_features(df: pd.DataFrame, cols: List[str]) -> List[str]:
    out = []
    for col in cols:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            if df[col].notna().any():
                out.append(col)
    return out


def fit_predict(df: pd.DataFrame, feature_cols: List[str], target: str, group_name: str) -> tuple[list[dict], pd.DataFrame]:
    train = df[df["split"] == "train"].copy()
    rows: list[dict] = []
    pred_frames = []
    if train.empty or train[target].nunique() < 2:
        return rows, pd.DataFrame()

    X_train = train[feature_cols]
    y_train = train[target].astype(int).to_numpy()

    model = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=0.5,
                    solver="liblinear",
                    random_state=17,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    for split in ["train", "val", "test"]:
        part = df[df["split"] == split].copy()
        if part.empty:
            continue
        y = part[target].astype(int).to_numpy()
        p = model.predict_proba(part[feature_cols])[:, 1]
        rows.append(metric_row(y, p, split, group_name, len(feature_cols)))
        pred_frames.append(
            pd.DataFrame(
                {
                    "eid": part["eid"].to_numpy(),
                    "split": split,
                    "model": group_name,
                    "y_true": y,
                    "y_prob": p,
                }
            )
        )
    return rows, pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="ecg-af-prognosis-AAAI-2027/configs/af_hf_experiment.json",
        type=Path,
    )
    parser.add_argument("--groups", nargs="*", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)

    manifest_path = Path(cfg["outputs"]["manifest"])
    groups_path = Path(cfg["outputs"]["feature_groups"])
    metrics_path = Path(cfg["outputs"]["baseline_metrics"])
    preds_path = Path(cfg["outputs"]["baseline_predictions"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    preds_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    groups = load_groups(groups_path)
    target = cfg["target"]
    eligible = cfg["eligible"]
    df = df[df[eligible] == 1].copy()
    df[target] = df[target].astype(int)

    default_groups = [
        "image_score",
        "signal_scores",
        "image_plus_signal_scores",
        "morph_rhythm",
        "morph_global_duration",
        "morph_st_t",
        "morph_qrs_amp",
        "morph_all",
        "image_plus_morph_all",
        "image_plus_signal_scores_plus_morph_all",
    ]
    group_names = args.groups or default_groups

    metric_rows = []
    pred_frames = []
    skipped = {}
    for group_name in group_names:
        cols = valid_features(df, groups.get(group_name, []))
        if not cols:
            skipped[group_name] = "no_valid_features"
            continue
        rows, preds = fit_predict(df, cols, target=target, group_name=group_name)
        metric_rows.extend(rows)
        if not preds.empty:
            pred_frames.append(preds)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(metrics_path, index=False)
    if pred_frames:
        pd.concat(pred_frames, ignore_index=True).to_csv(preds_path, index=False)
    else:
        pd.DataFrame().to_csv(preds_path, index=False)

    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote predictions: {preds_path}")
    if skipped:
        print("Skipped groups:", json.dumps(skipped, indent=2))
    if not metrics.empty:
        print(metrics[metrics["split"] == "test"].sort_values("auroc", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
