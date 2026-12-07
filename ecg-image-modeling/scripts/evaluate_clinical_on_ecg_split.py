#!/usr/bin/env python3
"""Evaluate pure clinical predictions on ECG-matched split eids.

This reuses the already generated pure-clinical prediction file and filters it to
the ECG master split. Metrics follow the original clinical multitask metrics:
AUROC/AUPRC for prevalent and incident labels, plus onset accuracy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


DISEASES = ["AF", "IHD"]


def safe_auc(y, score, kind: str = "roc") -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    if kind == "pr":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


def evaluate(df: pd.DataFrame) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for disease in DISEASES:
        for task in ["prevalent", "incident"]:
            y = df[f"{disease}_{task}_label"].to_numpy()
            score = df[f"{disease}_{task}_score"].to_numpy()
            metrics[f"{disease}_{task}_auroc"] = safe_auc(y, score)
            metrics[f"{disease}_{task}_auprc"] = safe_auc(y, score, "pr")
            metrics[f"{disease}_{task}_rate"] = float(np.mean(y)) if len(y) else float("nan")
        onset_col = f"{disease}_onset_label"
        pred_col = f"{disease}_onset_pred_bin"
        if onset_col in df.columns and pred_col in df.columns:
            valid = pd.to_numeric(df[onset_col], errors="coerce").fillna(-100).astype(int) >= 0
            if valid.any():
                metrics[f"{disease}_onset_accuracy"] = float(
                    (
                        pd.to_numeric(df.loc[valid, onset_col], errors="coerce").astype(int)
                        == pd.to_numeric(df.loc[valid, pred_col], errors="coerce").astype(int)
                    ).mean()
                )
            else:
                metrics[f"{disease}_onset_accuracy"] = float("nan")
    metrics["n_eids"] = int(df["eid"].nunique())
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pure clinical predictions on ECG-matched splits.")
    parser.add_argument(
        "--clinical-pred",
        default="modeling/outputs/predictions/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute_predictions.csv",
    )
    parser.add_argument("--ecg-split", default="modeling/outputs/manifests/master_eid_split.csv")
    parser.add_argument("--out-tag", default="clinical_setmae_on_ecg_matched_split")
    parser.add_argument("--metric-dir", default="modeling/outputs/metrics")
    parser.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    args = parser.parse_args()

    pred = pd.read_csv(args.clinical_pred, low_memory=False)
    split = pd.read_csv(args.ecg_split, low_memory=False)
    pred["eid"] = pd.to_numeric(pred["eid"], errors="coerce").astype("Int64")
    split["eid"] = pd.to_numeric(split["eid"], errors="coerce").astype("Int64")

    pred = pred.drop(columns=["split"], errors="ignore")
    df = split[["eid", "split"]].merge(pred, on="eid", how="inner")

    metrics = {
        "source": {
            "clinical_predictions": args.clinical_pred,
            "ecg_split": args.ecg_split,
            "n_overlap_eids": int(df["eid"].nunique()),
        }
    }
    for split_name in ["train", "val", "test"]:
        metrics[split_name] = evaluate(df[df["split"] == split_name].copy())

    metric_dir = Path(args.metric_dir)
    pred_dir = Path(args.prediction_dir)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_path = metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = pred_dir / f"{args.out_tag}_predictions.csv"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    df.to_csv(pred_path, index=False)

    print(json.dumps(metrics["test"], indent=2))
    print(f"[clinical-ecg] wrote metrics: {metric_path}")
    print(f"[clinical-ecg] wrote predictions: {pred_path}")


if __name__ == "__main__":
    main()
