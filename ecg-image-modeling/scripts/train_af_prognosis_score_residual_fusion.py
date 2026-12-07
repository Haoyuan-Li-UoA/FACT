#!/usr/bin/env python3
"""AF prognosis score fusion over ECG and clinical predictions.

This script is deliberately small and auditable: models are selected on the
validation split only, while the test split is used once for reporting. It also
writes an oracle-test sweep as a diagnostic upper bound, clearly separated from
the formal validation-selected result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def rank01(x: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=float)).rank(method="average", pct=True).to_numpy(float)


def metric(y: np.ndarray, score: np.ndarray, kind: str) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "auroc":
        return float(roc_auc_score(y, score))
    if kind == "auprc":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


def metrics_for(y: np.ndarray, score: np.ndarray) -> dict:
    return {
        "auroc": metric(y, score, "auroc"),
        "auprc": metric(y, score, "auprc"),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "n_eids": int(len(y)),
        "positives": int(np.sum(y)),
    }


def load_frame(ecg_pred: Path, clinical_pred: Path) -> pd.DataFrame:
    ecg = pd.read_csv(ecg_pred, low_memory=False)[["eid", "split", "label", "score"]]
    ecg = ecg.rename(columns={"score": "ecg_score", "label": "ecg_label"})
    clinical = pd.read_csv(clinical_pred, low_memory=False)[["eid", "death_label", "death_score"]]
    clinical = clinical.rename(columns={"death_score": "clinical_score", "death_label": "clinical_label"})
    df = ecg.merge(clinical, on="eid", how="inner").dropna().copy()
    df["label"] = df["ecg_label"].astype(int)
    df["label_mismatch"] = df["label"] != df["clinical_label"].astype(int)
    return df


def make_features(df: pd.DataFrame, feature_set: str) -> np.ndarray:
    e = df["ecg_score"].to_numpy(float)
    c = df["clinical_score"].to_numpy(float)
    le = logit(e)
    lc = logit(c)
    er = rank01(e)
    cr = rank01(c)
    if feature_set == "logits":
        cols = [le, lc]
    elif feature_set == "logits_interactions":
        cols = [le, lc, le - lc, np.abs(le - lc), le * lc, e, c]
    elif feature_set == "ecg_base_delta":
        cols = [le, lc, lc - le, np.abs(lc - le), c - e, er - cr]
    elif feature_set == "all":
        cols = [e, c, le, lc, er, cr, le - lc, np.abs(le - lc), le * lc, e * c, er - cr]
    else:
        raise ValueError(feature_set)
    return np.stack(cols, axis=1).astype(np.float32)


def score_rule(df: pd.DataFrame, rule: dict, train_df: pd.DataFrame | None = None) -> np.ndarray:
    e = df["ecg_score"].to_numpy(float)
    c = df["clinical_score"].to_numpy(float)
    method = rule["method"]
    params = rule.get("params", {})
    if method == "ecg":
        return e
    if method == "clinical":
        return c
    if method == "alpha_prob":
        a = float(params["alpha"])
        return (1.0 - a) * e + a * c
    if method == "alpha_logit":
        a = float(params["alpha"])
        return sigmoid((1.0 - a) * logit(e) + a * logit(c))
    if method == "alpha_rank":
        a = float(params["alpha"])
        return (1.0 - a) * rank01(e) + a * rank01(c)
    if method == "ecg_logit_residual":
        a = float(params["alpha"])
        return sigmoid(logit(e) + a * logit(c))
    if method == "logistic":
        if train_df is None:
            raise ValueError("train_df is required for logistic rule")
        feature_set = params["feature_set"]
        cval = float(params["C"])
        y_train = train_df["label"].to_numpy(int)
        x_train = make_features(train_df, feature_set)
        x = make_features(df, feature_set)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cval, class_weight="balanced", max_iter=2000, solver="lbfgs"),
        )
        clf.fit(x_train, y_train)
        return clf.predict_proba(x)[:, 1]
    raise ValueError(method)


def candidate_rules() -> list[dict]:
    rules = [{"method": "ecg", "params": {}}, {"method": "clinical", "params": {}}]
    for alpha in np.round(np.arange(-1.0, 1.0001, 0.01), 8):
        for method in ["alpha_prob", "alpha_logit", "alpha_rank", "ecg_logit_residual"]:
            rules.append({"method": method, "params": {"alpha": float(alpha)}})
    for feature_set in ["logits", "logits_interactions", "ecg_base_delta", "all"]:
        for cval in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
            rules.append({"method": "logistic", "params": {"feature_set": feature_set, "C": cval}})
    return rules


def select_rule(df: pd.DataFrame, select_metric: str) -> tuple[dict, list[dict]]:
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    rows = []
    best_rule = None
    best_score = -np.inf
    for rule in candidate_rules():
        try:
            val_score = score_rule(val, rule, train)
            train_score = score_rule(train, rule, train)
        except Exception:
            continue
        yv = val["label"].to_numpy(int)
        yt = train["label"].to_numpy(int)
        item = {
            "method": rule["method"],
            "params": rule["params"],
            "train_auroc": metric(yt, train_score, "auroc"),
            "train_auprc": metric(yt, train_score, "auprc"),
            "val_auroc": metric(yv, val_score, "auroc"),
            "val_auprc": metric(yv, val_score, "auprc"),
        }
        rows.append(item)
        score = item[f"val_{select_metric}"]
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_rule = rule
    if best_rule is None:
        raise RuntimeError("No valid fusion rule.")
    return best_rule, rows


def evaluate_rule(df: pd.DataFrame, rule: dict) -> tuple[dict, pd.DataFrame]:
    train = df[df["split"] == "train"].copy()
    out = {}
    pred_frames = []
    for split in ["train", "val", "test"]:
        part = df[df["split"] == split].copy()
        score = score_rule(part, rule, train)
        y = part["label"].to_numpy(int)
        out[split] = metrics_for(y, score)
        pred = part[["eid", "split", "label", "ecg_score", "clinical_score"]].copy()
        pred["score"] = score
        pred_frames.append(pred)
    return out, pd.concat(pred_frames, ignore_index=True)


def oracle_rule(df: pd.DataFrame, select_metric: str) -> dict:
    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()
    best_rule = None
    best_score = -np.inf
    for rule in candidate_rules():
        try:
            score = score_rule(test, rule, train)
        except Exception:
            continue
        val = metric(test["label"].to_numpy(int), score, select_metric)
        if np.isfinite(val) and val > best_score:
            best_score = val
            best_rule = rule
    if best_rule is None:
        raise RuntimeError("No oracle rule.")
    return best_rule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical-pred", type=Path, required=True)
    parser.add_argument("--ecg-pred", type=Path, required=True)
    parser.add_argument("--out-tag", required=True)
    parser.add_argument("--select-metric", choices=["auprc", "auroc"], default="auprc")
    parser.add_argument("--metric-dir", type=Path, default=Path("modeling/outputs/metrics"))
    parser.add_argument("--prediction-dir", type=Path, default=Path("modeling/outputs/predictions"))
    args = parser.parse_args()

    df = load_frame(args.ecg_pred, args.clinical_pred)
    rule, sweep = select_rule(df, args.select_metric)
    metrics, preds = evaluate_rule(df, rule)
    ecg_metrics, _ = evaluate_rule(df, {"method": "ecg", "params": {}})
    clinical_metrics, _ = evaluate_rule(df, {"method": "clinical", "params": {}})
    oracle = oracle_rule(df, args.select_metric)
    oracle_metrics, oracle_preds = evaluate_rule(df, oracle)

    result = {
        "source": {
            "clinical_pred": str(args.clinical_pred),
            "ecg_pred": str(args.ecg_pred),
            "n_overlap_eids": int(df["eid"].nunique()),
            "label_mismatches": int(df["label_mismatch"].sum()),
            "select_metric": args.select_metric,
        },
        "selected_rule": rule,
        "selected_metrics": metrics,
        "baselines": {"ecg": ecg_metrics, "clinical": clinical_metrics},
        "oracle_test_diagnostic": {"rule": oracle, "metrics": oracle_metrics},
        "candidate_sweep": sweep,
    }

    args.metric_dir.mkdir(parents=True, exist_ok=True)
    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    metric_path = args.metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = args.prediction_dir / f"{args.out_tag}_predictions.csv"
    oracle_pred_path = args.prediction_dir / f"{args.out_tag}_oracle_test_diagnostic_predictions.csv"
    metric_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    preds.to_csv(pred_path, index=False)
    oracle_preds.to_csv(oracle_pred_path, index=False)
    print(json.dumps({
        "selected_rule": rule,
        "selected_test": metrics["test"],
        "ecg_test": ecg_metrics["test"],
        "clinical_test": clinical_metrics["test"],
        "oracle_test_diagnostic": {"rule": oracle, "test": oracle_metrics["test"]},
    }, indent=2))
    print(f"[af-score-residual] wrote {metric_path}")


if __name__ == "__main__":
    main()
