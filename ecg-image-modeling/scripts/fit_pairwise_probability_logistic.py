#!/usr/bin/env python3
"""Fit task-wise logistic regression over clinical and ECG probabilities.

This is the deliberately simple physician-facing fusion baseline:
for each task, use only two inputs from the same task,

    clinical_probability, ecg_probability

and refit a logistic regression probability. No cross-task scores and no deep
fusion features are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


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


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def read_prediction(path: Path, suffix: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    keep = ["eid"]
    if "split" in df.columns:
        keep.append("split")
    for d, t in TASKS:
        score = f"{d}_{t}_score"
        label = f"{d}_{t}_label"
        if score in df.columns:
            keep.append(score)
        if label in df.columns:
            keep.append(label)
    out = df[[c for c in keep if c in df.columns]].copy()
    rename = {}
    for d, t in TASKS:
        score = f"{d}_{t}_score"
        if score in out.columns:
            rename[score] = f"{d}_{t}_score_{suffix}"
    return out.rename(columns=rename)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical-pred", default="modeling/outputs/predictions/clinical_setmae_on_ecg_matched_split_predictions.csv")
    parser.add_argument("--ecg-pred", default="modeling/outputs/predictions/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv")
    parser.add_argument("--out-tag", default="pairwise_logistic_clinical_ecg_patch")
    parser.add_argument("--metric-dir", default="modeling/outputs/metrics")
    parser.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    parser.add_argument("--feature-transform", choices=["prob", "logit", "both"], default="logit")
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--train-split", choices=["train", "train_val"], default="train")
    parser.add_argument("--label-source", choices=["clinical", "ecg"], default="clinical")
    args = parser.parse_args()

    clinical = read_prediction(Path(args.clinical_pred), "clinical")
    ecg = read_prediction(Path(args.ecg_pred), "ecg")
    if args.label_source == "clinical":
        base = clinical.copy()
        ecg_cols = ["eid"] + [c for c in ecg.columns if c.endswith("_ecg")]
        base = base.merge(ecg[ecg_cols], on="eid", how="inner")
    else:
        base = ecg.copy()
        clinical_cols = ["eid"] + [c for c in clinical.columns if c.endswith("_clinical")]
        base = base.merge(clinical[clinical_cols], on="eid", how="inner")
    base = base.dropna(subset=["eid", "split"]).copy()

    metrics: dict[str, dict] = {"source": vars(args) | {"n_overlap_eids": int(base["eid"].nunique())}}
    pred_frames = []
    for split in ["train", "val", "test"]:
        pred_frames.append(base.loc[base["split"] == split, ["eid", "split"]].copy())

    selected = {}
    for d, t in TASKS:
        key = f"{d}_{t}"
        label_col = f"{key}_label"
        clin_col = f"{key}_score_clinical"
        ecg_col = f"{key}_score_ecg"
        need = [label_col, clin_col, ecg_col, "split"]
        task_df = base.dropna(subset=need).copy()

        def make_x(df: pd.DataFrame) -> np.ndarray:
            raw = df[[clin_col, ecg_col]].to_numpy(float)
            if args.feature_transform == "prob":
                return raw
            if args.feature_transform == "logit":
                return logit(raw)
            return np.concatenate([raw, logit(raw)], axis=1)

        train_mask = task_df["split"].eq("train")
        if args.train_split == "train_val":
            train_mask = task_df["split"].isin(["train", "val"])
        train_df = task_df.loc[train_mask].copy()
        if train_df[label_col].nunique() < 2:
            raise RuntimeError(f"{key} has only one class in training split")

        scaler = StandardScaler()
        x_train = scaler.fit_transform(make_x(train_df))
        y_train = train_df[label_col].to_numpy(int)
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced" if args.class_weight == "balanced" else None,
            max_iter=3000,
            solver="lbfgs",
        )
        clf.fit(x_train, y_train)
        selected[key] = {
            "coef": clf.coef_.round(6).tolist(),
            "intercept": clf.intercept_.round(6).tolist(),
            "train_n": int(len(train_df)),
        }

        for i, split in enumerate(["train", "val", "test"]):
            part = task_df.loc[task_df["split"] == split].copy()
            x = scaler.transform(make_x(part))
            score = clf.predict_proba(x)[:, 1]
            y = part[label_col].to_numpy(int)
            if split not in metrics:
                metrics[split] = {}
            metrics[split][f"{key}_auroc"] = safe_metric(y, score, "roc")
            metrics[split][f"{key}_auprc"] = safe_metric(y, score, "pr")
            metrics[split][f"{key}_brier"] = safe_metric(y, score, "brier")
            metrics[split][f"{key}_positive_rate"] = float(np.mean(y)) if len(y) else float("nan")
            metrics[split][f"{key}_n_eids"] = int(len(part))
            pred_frames[i][f"{key}_label"] = y
            pred_frames[i][f"{key}_score"] = score

    metrics["selected"] = selected
    for split in ["train", "val", "test"]:
        vals = [metrics[split].get(f"{d}_{t}_auroc", float("nan")) for d, t in TASKS]
        metrics[split]["mean_task_auroc"] = float(np.nanmean(vals))

    metric_dir = Path(args.metric_dir)
    pred_dir = Path(args.prediction_dir)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_path = metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = pred_dir / f"{args.out_tag}_predictions.csv"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_path, index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"[pairwise-logistic] wrote {metric_path}")
    print(f"[pairwise-logistic] wrote {pred_path}")


if __name__ == "__main__":
    main()
