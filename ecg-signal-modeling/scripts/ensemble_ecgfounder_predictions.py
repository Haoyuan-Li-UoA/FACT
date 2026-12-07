#!/usr/bin/env python3
"""Validation-selected averaging ensembles for ECGFounder prediction CSVs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


TASK_COLUMNS = {
    "af_prevalent": ("AF_prevalent_label", "AF_prevalent_eligible", "AF_prevalent_score"),
    "ihd_prevalent": ("IHD_prevalent_label", "IHD_prevalent_eligible", "IHD_prevalent_score"),
    "af_5y": ("AF_5y_incident_label", "AF_5y_incident_eligible", "AF_5y_incident_score"),
    "ihd_5y": ("IHD_5y_incident_label", "IHD_5y_incident_eligible", "IHD_5y_incident_score"),
    "af_hf": ("AF_HF_5y_label", "AF_HF_5y_eligible", "AF_HF_5y_score"),
    "ihd_death": ("IHD_death_5y_label", "IHD_death_5y_eligible", "IHD_death_5y_score"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=sorted(TASK_COLUMNS), required=True)
    p.add_argument("--predictions", nargs="+", required=True, help="Prediction CSVs to ensemble.")
    p.add_argument("--names", nargs="*", default=None, help="Optional short model names.")
    p.add_argument("--metric", choices=["auroc", "auprc"], default="auroc", help="Validation metric for weight selection.")
    p.add_argument("--step", type=float, default=0.05, help="Grid step for convex weights.")
    p.add_argument("--out-tag", required=True)
    return p.parse_args()


def safe_metric(y: np.ndarray, score: np.ndarray, metric: str) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    if metric == "auroc":
        return float(roc_auc_score(y, score))
    return float(average_precision_score(y, score))


def all_weight_vectors(n: int, step: float) -> list[np.ndarray]:
    units = int(round(1.0 / step))
    if not np.isclose(units * step, 1.0):
        raise ValueError("--step must divide 1.0 exactly, e.g. 0.1, 0.05, 0.02")
    out: list[np.ndarray] = []
    for combo in itertools.product(range(units + 1), repeat=n):
        if sum(combo) == units:
            out.append(np.asarray(combo, dtype=np.float64) / units)
    return out


def read_prediction(path: Path, task: str) -> pd.DataFrame:
    label_col, eligible_col, score_col = TASK_COLUMNS[task]
    df = pd.read_csv(path)
    required = ["eid", "split", label_col, eligible_col, score_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df[required].copy()


def main() -> None:
    args = parse_args()
    paths = [Path(p) for p in args.predictions]
    names = args.names or [p.stem.replace("_predictions", "") for p in paths]
    if len(names) != len(paths):
        raise ValueError("--names length must match --predictions")

    label_col, eligible_col, score_col = TASK_COLUMNS[args.task]
    frames = [read_prediction(p, args.task) for p in paths]
    base = frames[0].copy()
    score_cols = [f"score_{i}" for i in range(len(frames))]
    base[score_cols[0]] = base.pop(score_col).to_numpy(np.float64)
    for i, df in enumerate(frames[1:], start=1):
        same_index = (
            len(df) == len(base)
            and df["eid"].equals(base["eid"])
            and df["split"].equals(base["split"])
            and df[label_col].equals(base[label_col])
            and df[eligible_col].equals(base[eligible_col])
        )
        if not same_index:
            raise ValueError(f"{paths[i]} is not row-aligned with {paths[0]}")
        base[score_cols[i]] = df[score_col].to_numpy(np.float64)

    weights = all_weight_vectors(len(paths), args.step)
    val_mask = (base["split"] == "val") & (base[eligible_col].astype(int) == 1)
    test_mask = (base["split"] == "test") & (base[eligible_col].astype(int) == 1)
    y_val = base.loc[val_mask, label_col].to_numpy(int)
    y_test = base.loc[test_mask, label_col].to_numpy(int)
    scores_val = base.loc[val_mask, score_cols].to_numpy(np.float64)
    scores_test = base.loc[test_mask, score_cols].to_numpy(np.float64)

    single = {}
    for name, col in zip(names, score_cols):
        single[name] = {
            "val_auroc": safe_metric(y_val, base.loc[val_mask, col].to_numpy(), "auroc"),
            "val_auprc": safe_metric(y_val, base.loc[val_mask, col].to_numpy(), "auprc"),
            "test_auroc": safe_metric(y_test, base.loc[test_mask, col].to_numpy(), "auroc"),
            "test_auprc": safe_metric(y_test, base.loc[test_mask, col].to_numpy(), "auprc"),
        }

    best_w = None
    best_val = -np.inf
    for w in weights:
        pred_val = scores_val @ w
        val = safe_metric(y_val, pred_val, args.metric)
        if np.isfinite(val) and val > best_val:
            best_val = val
            best_w = w
    if best_w is None:
        raise RuntimeError("No valid validation metric could be computed.")

    pred_val = scores_val @ best_w
    pred_test = scores_test @ best_w
    result = {
        "task": args.task,
        "metric_selected_on_val": args.metric,
        "names": names,
        "prediction_files": [str(p) for p in paths],
        "weights": {name: float(w) for name, w in zip(names, best_w)},
        "val_n": int(len(y_val)),
        "val_pos": int(y_val.sum()),
        "test_n": int(len(y_test)),
        "test_pos": int(y_test.sum()),
        "val_auroc": safe_metric(y_val, pred_val, "auroc"),
        "val_auprc": safe_metric(y_val, pred_val, "auprc"),
        "test_auroc": safe_metric(y_test, pred_test, "auroc"),
        "test_auprc": safe_metric(y_test, pred_test, "auprc"),
        "single_models": single,
    }

    out_dir = Path("ecg-signal-modeling/outputs/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.out_tag}_ensemble_metrics.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
