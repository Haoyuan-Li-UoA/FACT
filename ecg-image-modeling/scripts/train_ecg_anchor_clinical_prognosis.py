#!/usr/bin/env python3
"""Pure-clinical ECG-anchor prognosis baselines.

The endpoint is anchored at ECG_Date, but the clinical feature table is anchored
at UKB baseline. This script adds explicit time-anchor features such as
baseline_to_ecg_gap and age_at_ecg, then trains/evaluates clinical-only models
on the ECG prognosis split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURES = ROOT / "ukb_all/clinical_features_raw.csv"
DEFAULT_LABELS = ROOT / "ukb_all/ecg_af_ihd_prognosis_labels.csv"
DEFAULT_ECG_FEATURE_DIR = ROOT / "modeling/outputs/features/pulse_patch_lowq"


CLINICAL_SCORE_FILES = {
    ("AF", "cls"): ROOT / "modeling/outputs/predictions/clinical_prognosis_af_5y_cls_ecg_aligned_predictions.csv",
    ("AF", "attn_pool"): ROOT / "modeling/outputs/predictions/clinical_prognosis_af_5y_attn_pool_ecg_aligned_predictions.csv",
    ("AF", "token_mean"): ROOT / "modeling/outputs/predictions/clinical_prognosis_af_5y_token_mean_ecg_aligned_predictions.csv",
    ("AF", "token_transformer"): ROOT / "modeling/outputs/predictions/clinical_prognosis_af_5y_token_transformer_ecg_aligned_predictions.csv",
    ("IHD", "cls"): ROOT / "modeling/outputs/predictions/clinical_prognosis_ihd_5y_cls_ecg_aligned_predictions.csv",
    ("IHD", "attn_pool"): ROOT / "modeling/outputs/predictions/clinical_prognosis_ihd_5y_attn_pool_ecg_aligned_predictions.csv",
    ("IHD", "token_mean"): ROOT / "modeling/outputs/predictions/clinical_prognosis_ihd_5y_token_mean_ecg_aligned_predictions.csv",
    ("IHD", "token_transformer"): ROOT / "modeling/outputs/predictions/clinical_prognosis_ihd_5y_token_transformer_ecg_aligned_predictions.csv",
}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def safe_metric(y: np.ndarray, score: np.ndarray, kind: str) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "auroc":
        return float(roc_auc_score(y, score))
    if kind == "auprc":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


def score_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    return {
        "auroc": safe_metric(y, score, "auroc"),
        "auprc": safe_metric(y, score, "auprc"),
        "n": int(len(y)),
        "positives": int(np.sum(y)),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
    }


def load_ecg_split(feature_dir: Path, split_override: Path | None = None,
                   split_override_col: str = "ihd_prognosis_split") -> pd.DataFrame:
    meta = pd.read_csv(feature_dir / "metadata.csv", usecols=["eid", "split"], low_memory=False)
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce").astype("Int64")
    meta = meta.dropna(subset=["eid"]).drop_duplicates("eid").copy()
    if split_override is not None:
        ov = pd.read_csv(split_override, usecols=["eid", split_override_col], low_memory=False)
        ov["eid"] = pd.to_numeric(ov["eid"], errors="coerce").astype("Int64")
        meta = meta.merge(ov, on="eid", how="inner")
        meta["split"] = meta[split_override_col]
        meta = meta.drop(columns=[split_override_col])
        print(f"[load_ecg_split] split overridden from {split_override}")
    return meta


def load_task_frame(task: str, args: argparse.Namespace) -> pd.DataFrame:
    task = task.upper()
    split_override = getattr(args, "split_override", None)
    split_override_col = getattr(args, "split_override_col", "ihd_prognosis_split")
    split = load_ecg_split(args.ecg_feature_dir, split_override, split_override_col)
    labels = pd.read_csv(args.labels, low_memory=False)
    labels["eid"] = pd.to_numeric(labels["eid"], errors="coerce").astype("Int64")
    cohort_col = f"{task}_ecg_prognosis_cohort"
    label_col = f"{task}_ecg_prog_death_{args.horizon}y"
    eligible_col = f"{label_col}_eligible"
    keep = ["eid", "ECG_Date", cohort_col, label_col, eligible_col]
    frame = split.merge(labels[keep], on="eid", how="inner")
    cohort = pd.to_numeric(frame[cohort_col], errors="coerce").fillna(0).astype(int).eq(1)
    eligible = pd.to_numeric(frame[eligible_col], errors="coerce").fillna(0).astype(int).eq(1)
    frame = frame[cohort & eligible].copy()
    frame["label"] = pd.to_numeric(frame[label_col], errors="coerce").fillna(0).astype(int)
    frame["task_cohort"] = pd.to_numeric(frame[cohort_col], errors="coerce").fillna(0).astype(int)

    raw = pd.read_csv(args.clinical_features, low_memory=False)
    raw["eid"] = pd.to_numeric(raw["eid"], errors="coerce").astype("Int64")
    frame = frame.merge(raw, on="eid", how="inner")
    frame["ECG_Date"] = pd.to_datetime(frame["ECG_Date"], errors="coerce")
    frame["ukb_assessment_date"] = pd.to_datetime(frame["ukb_assessment_date"], errors="coerce")
    frame["baseline_to_ecg_years"] = (frame["ECG_Date"] - frame["ukb_assessment_date"]).dt.days / 365.25
    frame["age_at_ecg"] = pd.to_numeric(frame["age"], errors="coerce") + frame["baseline_to_ecg_years"]
    frame["is_anchor_missing"] = frame["baseline_to_ecg_years"].isna().astype(float)
    return frame.dropna(subset=["split", "label"]).reset_index(drop=True)


def build_raw_feature_matrix(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    excluded = {
        "eid",
        "split",
        "label",
        "task_cohort",
        "ECG_Date",
        "ukb_assessment_date",
    }
    cols = []
    for col in df.columns:
        if col in excluded:
            continue
        if col.endswith("_Date"):
            continue
        if "_prog_" in col or col.endswith("_eligible") or col.endswith("_cohort"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    anchor_cols = ["baseline_to_ecg_years", "age_at_ecg", "is_anchor_missing"]
    if not args.include_anchor:
        cols = [c for c in cols if c not in anchor_cols]
    return df, cols


def select_logistic(train: pd.DataFrame, val: pd.DataFrame, cols: list[str], c_grid: list[float]) -> tuple[dict, object]:
    x_train = train[cols]
    y_train = train["label"].to_numpy(int)
    x_val = val[cols]
    y_val = val["label"].to_numpy(int)
    best = None
    best_model = None
    for c in c_grid:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="lbfgs"),
        )
        model.fit(x_train, y_train)
        score = model.predict_proba(x_val)[:, 1]
        metrics = score_metrics(y_val, score)
        item = {"C": c, **metrics}
        if best is None or item["auroc"] > best["auroc"]:
            best = item
            best_model = model
    assert best is not None and best_model is not None
    return best, best_model


def evaluate_model(model, frames: dict[str, pd.DataFrame], cols: list[str]) -> tuple[dict, pd.DataFrame]:
    metrics = {}
    preds = []
    for split, part in frames.items():
        score = model.predict_proba(part[cols])[:, 1]
        y = part["label"].to_numpy(int)
        metrics[split] = score_metrics(y, score)
        pred = part[["eid", "split", "label"]].copy()
        pred["score"] = score
        preds.append(pred)
    return metrics, pd.concat(preds, ignore_index=True)


def add_clinical_score_features(df: pd.DataFrame, task: str, rep: str) -> pd.DataFrame:
    path = CLINICAL_SCORE_FILES[(task.upper(), rep)]
    scores = pd.read_csv(path, low_memory=False)[["eid", "death_score"]].rename(columns={"death_score": f"{rep}_score"})
    scores["eid"] = pd.to_numeric(scores["eid"], errors="coerce").astype("Int64")
    out = df.merge(scores, on="eid", how="inner")
    out[f"{rep}_logit"] = logit(out[f"{rep}_score"].to_numpy(float))
    return out


def run_task(task: str, args: argparse.Namespace) -> dict:
    df = load_task_frame(task, args)
    frames = {split: df[df["split"].eq(split)].copy() for split in ["train", "val", "test"]}
    result: dict[str, dict] = {
        "source": {
            "task": task.upper(),
            "horizon": args.horizon,
            "include_anchor": args.include_anchor,
            "n_eids": int(df["eid"].nunique()),
            "split_counts": {k: int(v["eid"].nunique()) for k, v in frames.items()},
            "positives": {k: int(v["label"].sum()) for k, v in frames.items()},
        }
    }
    c_grid = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

    _, raw_cols = build_raw_feature_matrix(df, args)
    raw_best, raw_model = select_logistic(frames["train"], frames["val"], raw_cols, c_grid)
    raw_metrics, raw_preds = evaluate_model(raw_model, frames, raw_cols)
    result["raw_logistic"] = {"selected": raw_best, "n_features": len(raw_cols), "metrics": raw_metrics}
    raw_preds["model"] = "raw_logistic"

    score_pred_frames = [raw_preds]
    score_results = {}
    for rep in ["cls", "attn_pool", "token_mean", "token_transformer"]:
        scored = add_clinical_score_features(df, task, rep)
        score_cols = [f"{rep}_logit", "age_at_ecg", "baseline_to_ecg_years", "is_anchor_missing"]
        if not args.include_anchor:
            score_cols = [f"{rep}_logit"]
        score_frames = {split: scored[scored["split"].eq(split)].copy() for split in ["train", "val", "test"]}
        best, model = select_logistic(score_frames["train"], score_frames["val"], score_cols, c_grid)
        metrics, pred = evaluate_model(model, score_frames, score_cols)
        pred["model"] = f"{rep}_score_anchor_logistic"
        score_pred_frames.append(pred)
        score_results[rep] = {"selected": best, "features": score_cols, "metrics": metrics}
    result["score_anchor_logistic"] = score_results

    pred = pd.concat(score_pred_frames, ignore_index=True)
    return result, pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["AF", "IHD"], choices=["AF", "IHD", "af", "ihd"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--clinical-features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--ecg-feature-dir", type=Path, default=DEFAULT_ECG_FEATURE_DIR)
    parser.add_argument("--include-anchor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-tag", default="clinical_ecg_anchor_5y_death")
    parser.add_argument("--split-override", type=Path, default=None,
                        help="CSV with [eid, split_col] to override metadata.csv split")
    parser.add_argument("--split-override-col", default="ihd_prognosis_split")
    args = parser.parse_args()

    all_metrics = {}
    all_preds = []
    for task in [t.upper() for t in args.tasks]:
        metrics, pred = run_task(task, args)
        all_metrics[task] = metrics
        pred["task"] = task
        all_preds.append(pred)

    metric_dir = ROOT / "modeling/outputs/metrics"
    pred_dir = ROOT / "modeling/outputs/predictions"
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_path = metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = pred_dir / f"{args.out_tag}_predictions.csv"
    metric_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.concat(all_preds, ignore_index=True).to_csv(pred_path, index=False)
    print(json.dumps(all_metrics, indent=2))
    print(f"[ecg-anchor-clinical] wrote {metric_path}")
    print(f"[ecg-anchor-clinical] wrote {pred_path}")


if __name__ == "__main__":
    main()
