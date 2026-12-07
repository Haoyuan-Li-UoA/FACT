#!/usr/bin/env python3
"""Post-hoc score ensemble for clinical and fusion predictions.

This is the conservative multimodal setting:

    final_score = (1 - alpha) * clinical_score + alpha * fusion_score

Alpha is selected on the validation split for each task separately, then applied
unchanged to the test split. This preserves the clinical score path and only uses
ECG/fusion scores when they improve validation ranking.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


TASKS = [
    ("AF", "prevalent"),
    ("AF", "incident"),
    ("IHD", "prevalent"),
    ("IHD", "incident"),
]


def safe_metric(y, score, kind: str = "roc") -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    if kind == "pr":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


def choose_alpha(val: pd.DataFrame, disease: str, task: str, grid: np.ndarray) -> tuple[float, float]:
    y = val[f"{disease}_{task}_label"].to_numpy()
    clinical = val[f"{disease}_{task}_score_clinical"].to_numpy(float)
    fusion = val[f"{disease}_{task}_score_fusion"].to_numpy(float)
    best_alpha = 0.0
    best_auc = -float("inf")
    for alpha in grid:
        score = (1.0 - alpha) * clinical + alpha * fusion
        auc = safe_metric(y, score, "roc")
        if np.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best_alpha = float(alpha)
    return best_alpha, float(best_auc)


def evaluate_split(df: pd.DataFrame, split: str, alphas: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    part = df[df["split"] == split].copy()
    for disease, task in TASKS:
        key = f"{disease}_{task}"
        alpha = float(alphas[key])
        y = part[f"{key}_label"].to_numpy()
        score = (
            (1.0 - alpha) * part[f"{key}_score_clinical"].to_numpy(float)
            + alpha * part[f"{key}_score_fusion"].to_numpy(float)
        )
        out[f"{key}_auroc"] = safe_metric(y, score, "roc")
        out[f"{key}_auprc"] = safe_metric(y, score, "pr")
        out[f"{key}_positive_rate"] = float(np.mean(y)) if len(y) else float("nan")
        out[f"{key}_alpha_fusion"] = alpha
        out[f"{key}_n_eids"] = int(len(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate clinical + fusion post-hoc score ensemble.")
    parser.add_argument(
        "--clinical-pred",
        default="modeling/outputs/predictions/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute_predictions.csv",
    )
    parser.add_argument(
        "--fusion-pred",
        default="modeling/outputs/predictions/fusion_multitask_clipproj_clincls_crossattn_v2_predictions.csv",
    )
    parser.add_argument("--out-tag", default="score_ensemble_clinical_fusion_lowq_v2")
    parser.add_argument("--metric-dir", default="modeling/outputs/metrics")
    parser.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    parser.add_argument("--alpha-step", type=float, default=0.05)
    args = parser.parse_args()

    clinical = pd.read_csv(args.clinical_pred, low_memory=False)
    fusion = pd.read_csv(args.fusion_pred, low_memory=False)
    clinical["eid"] = pd.to_numeric(clinical["eid"], errors="coerce").astype("Int64")
    fusion["eid"] = pd.to_numeric(fusion["eid"], errors="coerce").astype("Int64")

    clinical_cols = ["eid"]
    fusion_cols = ["eid", "split"]
    for disease, task in TASKS:
        clinical_cols += [f"{disease}_{task}_score"]
        fusion_cols += [f"{disease}_{task}_score", f"{disease}_{task}_label"]

    df = fusion[fusion_cols].merge(
        clinical[clinical_cols],
        on="eid",
        how="inner",
        suffixes=("_fusion", "_clinical"),
    )
    df = df.dropna(subset=["eid", "split"]).copy()

    grid = np.round(np.arange(0.0, 1.0 + args.alpha_step / 2, args.alpha_step), 8)
    val = df[df["split"] == "val"].copy()
    alphas: dict[str, float] = {}
    val_best: dict[str, float] = {}
    for disease, task in TASKS:
        key = f"{disease}_{task}"
        alpha, auc = choose_alpha(val, disease, task, grid)
        alphas[key] = alpha
        val_best[f"{key}_selected_val_auroc"] = auc

    for disease, task in TASKS:
        key = f"{disease}_{task}"
        alpha = float(alphas[key])
        df[f"{key}_score_ensemble"] = (
            (1.0 - alpha) * df[f"{key}_score_clinical"].astype(float)
            + alpha * df[f"{key}_score_fusion"].astype(float)
        )

    metrics = {
        "source": {
            "clinical_predictions": args.clinical_pred,
            "fusion_predictions": args.fusion_pred,
            "alpha_step": args.alpha_step,
            "n_overlap_eids": int(df["eid"].nunique()),
        },
        "alphas": alphas,
        "val_selection": val_best,
        "train": evaluate_split(df, "train", alphas),
        "val": evaluate_split(df, "val", alphas),
        "test": evaluate_split(df, "test", alphas),
    }

    metric_dir = Path(args.metric_dir)
    pred_dir = Path(args.prediction_dir)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_path = metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = pred_dir / f"{args.out_tag}_predictions.csv"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    df.to_csv(pred_path, index=False)

    print(json.dumps(metrics["test"], indent=2))
    print(f"[ensemble] alphas: {alphas}")
    print(f"[ensemble] wrote metrics: {metric_path}")
    print(f"[ensemble] wrote predictions: {pred_path}")


if __name__ == "__main__":
    main()
