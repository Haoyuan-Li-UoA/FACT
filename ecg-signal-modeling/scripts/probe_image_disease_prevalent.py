#!/usr/bin/env python3
"""Probe frozen ECG *image* foundation embeddings on prevalent AF and IHD.

Image-side counterpart to ``probe_foundation_disease_prevalent.py`` (signal
side): frozen global embedding -> StandardScaler -> RidgeClassifier, alpha
selected on val AUROC, reported on test. Cohort is
``ecg-image-modeling/outputs/manifests/ukb_image_disease_cohort.csv`` (every
eid with a surviving disk image, joined to the signal-side train/val/test
split so results are directly comparable to the signal disease probe).
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.linalg import LinAlgWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=LinAlgWarning)

ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "features"
MANIFEST = ROOT / "ecg-image-modeling" / "outputs" / "manifests" / "ukb_image_disease_cohort.csv"
OUT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
PRED_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"

MODELS = [
    ("Raw CLIP-L/14-336", "raw_clip_ukb_image_disease.npz"),
    ("PULSE-7B", "pulse_ukb_image_disease.npz"),
    ("Qwen2.5-VL-3B", "qwen25vl_ukb_image_disease.npz"),
    ("BiomedCLIP", "biomedclip_ukb_image_disease.npz"),
]

TASKS = {
    "af_prevalent": {"label": "AF", "display": "AF prevalent"},
    "ihd_prevalent": {"label": "IHD", "display": "IHD prevalent"},
}

DEFAULT_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=["af_prevalent", "ihd_prevalent"])
    p.add_argument("--alpha-grid", nargs="+", type=float, default=DEFAULT_ALPHAS)
    p.add_argument("--out-tag", default="image_prevalent_disease_probe")
    return p.parse_args()


def safe_metric(y: np.ndarray, score: np.ndarray, metric: str) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    if metric == "auroc":
        return float(roc_auc_score(y, score))
    if metric == "auprc":
        return float(average_precision_score(y, score))
    raise ValueError(metric)


def load_embedding(npz_path: Path, manifest: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    cache = np.load(npz_path)
    emb = cache["features"].astype(np.float32)
    eids = cache["eids"].astype(int)
    lookup = {int(eid): i for i, eid in enumerate(eids)}
    df = manifest[manifest["eid"].isin(lookup)].copy()
    emb_idx = df["eid"].map(lookup).to_numpy()
    return df.reset_index(drop=True), emb[emb_idx]


def decision_scores(clf: Pipeline, x: np.ndarray) -> np.ndarray:
    return np.asarray(clf.decision_function(x), dtype=np.float64).reshape(-1)


def fit_best_probe(x_train, y_train, x_val, y_val, alpha_grid: list[float]):
    best = None
    val_rows = []
    for alpha in alpha_grid:
        clf = Pipeline([("scaler", StandardScaler()),
                         ("ridge", RidgeClassifier(alpha=float(alpha), class_weight="balanced"))])
        clf.fit(x_train, y_train)
        val_score = decision_scores(clf, x_val)
        auroc = safe_metric(y_val, val_score, "auroc")
        auprc = safe_metric(y_val, val_score, "auprc")
        val_rows.append({"alpha": float(alpha), "val_auroc": auroc, "val_auprc": auprc})
        if best is None or auroc > best["val_auroc"]:
            best = {"alpha": float(alpha), "val_auroc": auroc, "val_auprc": auprc, "model": clf}
    return best, val_rows


def evaluate_model(model_name: str, npz_name: str, task: str, manifest: pd.DataFrame, args: argparse.Namespace):
    npz_path = FEAT_DIR / npz_name
    if not npz_path.exists():
        return {"model": model_name, "task": task, "status": "missing", "path": str(npz_path)}, pd.DataFrame()

    df, x = load_embedding(npz_path, manifest)
    label_col = TASKS[task]["label"]
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
    valid = df[label_col].isin([0, 1]) & df["split"].isin(["train", "val", "test"])
    df = df[valid].reset_index(drop=True)
    x = x[valid.to_numpy()]
    y = df[label_col].to_numpy(np.int64)

    masks = {name: df["split"].to_numpy() == name for name in ["train", "val", "test"]}
    x_train, y_train = x[masks["train"]], y[masks["train"]]
    x_val, y_val = x[masks["val"]], y[masks["val"]]

    best, val_rows = fit_best_probe(x_train, y_train, x_val, y_val, args.alpha_grid)
    clf = best["model"]
    split_scores = {}
    pred_frames = []
    for split_name, mask in masks.items():
        score = decision_scores(clf, x[mask])
        yy = y[mask]
        split_scores[f"{split_name}_n"] = int(mask.sum())
        split_scores[f"{split_name}_pos"] = int(yy.sum())
        split_scores[f"{split_name}_auroc"] = safe_metric(yy, score, "auroc")
        split_scores[f"{split_name}_auprc"] = safe_metric(yy, score, "auprc")
        pred_frames.append(pd.DataFrame({
            "model": model_name, "task": task,
            "eid": df.loc[mask, "eid"].to_numpy(),
            "split": split_name, "label": yy, "score": score,
        }))

    metrics = {
        "model": model_name, "feature_file": npz_name, "task": task, "label_col": label_col,
        "status": "ok", "embedding_dim": int(x.shape[1]), "probe": "standardized_ridge_classifier",
        "best_alpha": float(best["alpha"]), "selection_metric": "val_auroc",
        "alpha_grid_results": val_rows, **split_scores,
    }
    return metrics, pd.concat(pred_frames, ignore_index=True)


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST)

    all_metrics = []
    all_preds = []
    for task in args.tasks:
        print(f"\n=== {TASKS[task]['display']} ===", flush=True)
        for model_name, npz_name in MODELS:
            print(f"Probing {model_name} ...", flush=True)
            metrics, preds = evaluate_model(model_name, npz_name, task, manifest, args)
            all_metrics.append(metrics)
            if not preds.empty:
                all_preds.append(preds)
                print(f"  alpha={metrics['best_alpha']:g}  "
                      f"val AUROC={metrics['val_auroc']:.4f} AUPRC={metrics['val_auprc']:.4f}  "
                      f"test AUROC={metrics['test_auroc']:.4f} AUPRC={metrics['test_auprc']:.4f}", flush=True)
            else:
                print(f"  skipped: {metrics.get('status')}", flush=True)

    out_json = OUT_DIR / f"{args.out_tag}.json"
    out_csv = OUT_DIR / f"{args.out_tag}.csv"
    pred_csv = PRED_DIR / f"{args.out_tag}_predictions.csv"
    out_json.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.DataFrame(all_metrics).to_csv(out_csv, index=False)
    if all_preds:
        pd.concat(all_preds, ignore_index=True).to_csv(pred_csv, index=False)
    print(f"\nSaved: {out_json}\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
