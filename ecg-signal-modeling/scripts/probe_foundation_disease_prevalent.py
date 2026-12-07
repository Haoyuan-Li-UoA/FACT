#!/usr/bin/env python3
"""Probe frozen ECG foundation embeddings on prevalent AF and IHD.

This is the disease analogue of ``probe_all_models.py``:

frozen global embedding -> StandardScaler -> RidgeClassifier.

The goal is not to beat the task-specific neural heads, but to compare which
foundation representations carry linearly accessible disease signal.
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
MANIFEST = ROOT / "ecg-signal-modeling" / "outputs" / "manifests" / "ukb_signal_tasks.csv"
OUT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
PRED_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"

MODELS = [
    ("ECGFounder", "ecgfounder_12lead_ukb_signal_tasks.npz"),
    ("HeartLang", "heartlang_base_ukb_signal_tasks.npz"),
    ("HuBERT-ECG", "hubert_ecg_base_ukb_signal_tasks.npz"),
    ("ST-MEM", "stmem_base_ukb_signal_tasks.npz"),
    ("ECG-FM", "ecgfm_ukb_signal_tasks.npz"),
    ("MERL", "merl_vit_ukb_signal_tasks.npz"),
    ("ECG-JEPA", "ecgjepa_ukb_signal_tasks.npz"),
    ("CLEF-M", "clef_medium_ukb_signal_tasks.npz"),
    ("ECGFM-KED", "ecgfm_ked_ukb_signal_tasks.npz"),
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
    p.add_argument("--limit-train", type=int, default=0, help="Optional train split cap for quick smoke tests.")
    p.add_argument("--out-tag", default="foundation_prevalent_disease_probe")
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
    if "manifest_index" in cache:
        idx = cache["manifest_index"].astype(int)
        lookup = {int(midx): i for i, midx in enumerate(idx)}
        df = manifest[manifest["manifest_index"].isin(lookup)].copy()
        emb_idx = df["manifest_index"].map(lookup).to_numpy()
    else:
        eids = cache["eids"].astype(int)
        lookup = {int(eid): i for i, eid in enumerate(eids)}
        df = manifest[manifest["eid"].isin(lookup)].copy()
        emb_idx = df["eid"].map(lookup).to_numpy()
    return df.reset_index(drop=True), emb[emb_idx]


def decision_scores(clf: Pipeline, x: np.ndarray) -> np.ndarray:
    score = clf.decision_function(x)
    return np.asarray(score, dtype=np.float64).reshape(-1)


def fit_best_probe(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, alpha_grid: list[float]):
    best = None
    val_rows = []
    for alpha in alpha_grid:
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "ridge",
                    RidgeClassifier(
                        alpha=float(alpha),
                        class_weight="balanced",
                    ),
                ),
            ]
        )
        clf.fit(x_train, y_train)
        val_score = decision_scores(clf, x_val)
        auroc = safe_metric(y_val, val_score, "auroc")
        auprc = safe_metric(y_val, val_score, "auprc")
        val_rows.append({"alpha": float(alpha), "val_auroc": auroc, "val_auprc": auprc})
        if best is None or auroc > best["val_auroc"]:
            best = {"alpha": float(alpha), "val_auroc": auroc, "val_auprc": auprc, "model": clf}
    return best, val_rows


def evaluate_model(model_name: str, npz_name: str, task: str, manifest: pd.DataFrame, args: argparse.Namespace) -> tuple[dict, pd.DataFrame]:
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
    if args.limit_train > 0:
        train_idx = np.where(masks["train"])[0][: args.limit_train]
        masks["train"] = np.zeros(len(df), dtype=bool)
        masks["train"][train_idx] = True

    x_train, y_train = x[masks["train"]], y[masks["train"]]
    x_val, y_val = x[masks["val"]], y[masks["val"]]
    x_test, y_test = x[masks["test"]], y[masks["test"]]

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
        pred_frames.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "task": task,
                    "eid": df.loc[mask, "eid"].to_numpy(),
                    "manifest_index": df.loc[mask, "manifest_index"].to_numpy(),
                    "split": split_name,
                    "label": yy,
                    "score": score,
                }
            )
        )

    metrics = {
        "model": model_name,
        "feature_file": npz_name,
        "task": task,
        "label_col": label_col,
        "status": "ok",
        "embedding_dim": int(x.shape[1]),
        "probe": "standardized_ridge_classifier",
        "best_alpha": float(best["alpha"]),
        "selection_metric": "val_auroc",
        "alpha_grid_results": val_rows,
        **split_scores,
    }
    return metrics, pd.concat(pred_frames, ignore_index=True)


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST).reset_index(names="manifest_index")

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
                print(
                    f"  alpha={metrics['best_alpha']:g}  "
                    f"val AUROC={metrics['val_auroc']:.4f} AUPRC={metrics['val_auprc']:.4f}  "
                    f"test AUROC={metrics['test_auroc']:.4f} AUPRC={metrics['test_auprc']:.4f}",
                    flush=True,
                )
            else:
                print(f"  skipped: {metrics.get('status')}", flush=True)

    out_json = OUT_DIR / f"{args.out_tag}.json"
    out_csv = OUT_DIR / f"{args.out_tag}.csv"
    pred_csv = PRED_DIR / f"{args.out_tag}_predictions.csv"
    out_json.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.DataFrame(all_metrics).to_csv(out_csv, index=False)
    if all_preds:
        pd.concat(all_preds, ignore_index=True).to_csv(pred_csv, index=False)

    ok = pd.DataFrame([m for m in all_metrics if m.get("status") == "ok"])
    if not ok.empty:
        print("\nSummary sorted by task/test AUROC:", flush=True)
        for task, part in ok.sort_values(["task", "test_auroc"], ascending=[True, False]).groupby("task", sort=False):
            print(f"\n{task}", flush=True)
            cols = ["model", "embedding_dim", "best_alpha", "val_auroc", "val_auprc", "test_auroc", "test_auprc", "test_pos", "test_n"]
            print(part[cols].to_string(index=False), flush=True)

    print(f"\nSaved metrics: {out_json}", flush=True)
    print(f"Saved table:   {out_csv}", flush=True)
    print(f"Saved preds:   {pred_csv}", flush=True)


if __name__ == "__main__":
    main()
