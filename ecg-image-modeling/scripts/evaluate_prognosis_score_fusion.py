#!/usr/bin/env python3
"""Validation-selected score fusion for UKB prognosis death prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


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


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def rank01(x: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=float)).rank(method="average", pct=True).to_numpy(float)


def standardize_clinical(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    return df[["eid", "split", "death_label", "death_score"]].rename(
        columns={"death_label": "label", "death_score": "clinical_score"}
    )


def standardize_ecg(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    keep = ["eid", "split", "label", "score"]
    return df[keep].rename(columns={"score": "ecg_score"})


def choose_rule(df: pd.DataFrame, alpha_grid: np.ndarray, topq_grid: list[float], select_metric: str) -> dict:
    val = df[df["split"] == "val"].copy()
    y = val["label"].to_numpy(int)
    clinical = val["clinical_score"].to_numpy(float)
    ecg = val["ecg_score"].to_numpy(float)
    candidates: list[tuple[str, dict, np.ndarray]] = [
        ("single", {"source": "clinical"}, clinical),
        ("single", {"source": "ecg"}, ecg),
    ]
    for alpha in alpha_grid:
        candidates.append(("alpha_prob", {"alpha": float(alpha)}, (1.0 - alpha) * clinical + alpha * ecg))
        candidates.append(("alpha_logit", {"alpha": float(alpha)}, sigmoid((1.0 - alpha) * logit(clinical) + alpha * logit(ecg))))
        candidates.append(("alpha_rank", {"alpha": float(alpha)}, (1.0 - alpha) * rank01(clinical) + alpha * rank01(ecg)))
    conf = np.abs(logit(ecg))
    for q in topq_grid:
        thr = np.quantile(conf, 1.0 - q)
        mask = conf >= thr
        for alpha in alpha_grid:
            score = clinical.copy()
            score[mask] = (1.0 - alpha) * clinical[mask] + alpha * ecg[mask]
            candidates.append(("selective_gate", {"alpha": float(alpha), "topq": float(q)}, score))

    x = val[["clinical_score", "ecg_score"]].to_numpy(float)
    if len(np.unique(y)) == 2 and len(y) >= 30:
        for c in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
            scaler = StandardScaler()
            xs = scaler.fit_transform(logit(x))
            try:
                clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, solver="lbfgs")
                clf.fit(xs, y)
                candidates.append(("val_logistic_stack", {"C": float(c)}, clf.predict_proba(xs)[:, 1]))
            except Exception:
                pass

    best = None
    best_score = -np.inf
    for method, params, score in candidates:
        metric = safe_metric(y, score, "pr" if select_metric == "auprc" else "roc")
        if np.isfinite(metric) and metric > best_score:
            best_score = metric
            best = {"method": method, "params": params, f"val_{select_metric}": float(metric)}
    if best is None:
        raise RuntimeError("No valid fusion candidate.")
    best["val_auroc"] = safe_metric(y, apply_rule(df, best, "val"), "roc")
    best["val_auprc"] = safe_metric(y, apply_rule(df, best, "val"), "pr")
    return best


def apply_rule(df: pd.DataFrame, rule: dict, split: str) -> np.ndarray:
    part = df[df["split"] == split].copy()
    clinical = part["clinical_score"].to_numpy(float)
    ecg = part["ecg_score"].to_numpy(float)
    method = rule["method"]
    params = rule["params"]
    if method == "single":
        return clinical if params["source"] == "clinical" else ecg
    if method == "alpha_prob":
        alpha = float(params["alpha"])
        return (1.0 - alpha) * clinical + alpha * ecg
    if method == "alpha_logit":
        alpha = float(params["alpha"])
        return sigmoid((1.0 - alpha) * logit(clinical) + alpha * logit(ecg))
    if method == "alpha_rank":
        alpha = float(params["alpha"])
        return (1.0 - alpha) * rank01(clinical) + alpha * rank01(ecg)
    if method == "selective_gate":
        alpha = float(params["alpha"])
        conf = np.abs(logit(ecg))
        thr = np.quantile(conf, 1.0 - float(params["topq"]))
        mask = conf >= thr
        score = clinical.copy()
        score[mask] = (1.0 - alpha) * clinical[mask] + alpha * ecg[mask]
        return score
    if method == "val_logistic_stack":
        val = df[df["split"] == "val"].copy()
        yv = val["label"].to_numpy(int)
        scaler = StandardScaler()
        xv = scaler.fit_transform(logit(val[["clinical_score", "ecg_score"]].to_numpy(float)))
        clf = LogisticRegression(C=float(params["C"]), class_weight="balanced", max_iter=2000, solver="lbfgs")
        clf.fit(xv, yv)
        xp = scaler.transform(logit(part[["clinical_score", "ecg_score"]].to_numpy(float)))
        return clf.predict_proba(xp)[:, 1]
    raise ValueError(method)


def evaluate(df: pd.DataFrame, rule: dict, split: str) -> tuple[dict, pd.DataFrame]:
    part = df[df["split"] == split].copy()
    y = part["label"].to_numpy(int)
    score = apply_rule(df, rule, split)
    out = part[["eid", "split", "label", "clinical_score", "ecg_score"]].copy()
    out["score"] = score
    metrics = {
        "auroc": safe_metric(y, score, "roc"),
        "auprc": safe_metric(y, score, "pr"),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "n_eids": int(len(y)),
        "positives": int(np.sum(y)),
    }
    return metrics, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["AF", "IHD", "af", "ihd"], required=True)
    parser.add_argument("--clinical-pred", type=Path, required=True)
    parser.add_argument("--ecg-pred", type=Path, required=True)
    parser.add_argument("--out-tag", required=True)
    parser.add_argument("--metric-dir", type=Path, default=Path("modeling/outputs/metrics"))
    parser.add_argument("--prediction-dir", type=Path, default=Path("modeling/outputs/predictions"))
    parser.add_argument("--alpha-step", type=float, default=0.02)
    parser.add_argument("--select-metric", choices=["auprc", "auroc"], default="auprc")
    args = parser.parse_args()

    clinical = standardize_clinical(args.clinical_pred)
    ecg = standardize_ecg(args.ecg_pred)
    clinical = clinical.rename(columns={"split": "clinical_split"})
    df = ecg.merge(clinical, on="eid", how="inner", suffixes=("_ecg", "_clinical"))
    df = df.rename(columns={"split": "ecg_split"})
    df["split"] = df["ecg_split"]
    df["label"] = df["label_ecg"].astype(int)
    label_mismatches = int((df["label_clinical"].astype(int).to_numpy() != df["label"].to_numpy()).sum())
    df = df[["eid", "split", "label", "clinical_score", "ecg_score"]].dropna().copy()

    alpha_grid = np.round(np.arange(0.0, 1.0 + args.alpha_step / 2, args.alpha_step), 8)
    rule = choose_rule(df, alpha_grid, [0.05, 0.10, 0.20, 0.30, 0.50], args.select_metric)
    metrics = {
        "source": {
            "task": args.task.upper(),
            "clinical_pred": str(args.clinical_pred),
            "ecg_pred": str(args.ecg_pred),
            "n_overlap_eids": int(df["eid"].nunique()),
            "select_metric": args.select_metric,
            "clinical_ecg_label_mismatches": label_mismatches,
            "label_source": "ecg",
        },
        "rule": rule,
    }
    preds = []
    for split in ["train", "val", "test"]:
        metrics[split], pred = evaluate(df, rule, split)
        pred["task"] = args.task.upper()
        preds.append(pred)

    args.metric_dir.mkdir(parents=True, exist_ok=True)
    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    metric_path = args.metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = args.prediction_dir / f"{args.out_tag}_predictions.csv"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.concat(preds, ignore_index=True).to_csv(pred_path, index=False)
    print(json.dumps(metrics["test"], indent=2))
    print("[prognosis-fusion] rule:")
    print(json.dumps(rule, indent=2))
    print(f"[prognosis-fusion] wrote {metric_path}")
    print(f"[prognosis-fusion] wrote {pred_path}")


if __name__ == "__main__":
    main()
