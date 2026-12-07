#!/usr/bin/env python3
"""Evaluate zero-shot VLM ordinal scores on the locked balanced sample."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/data/vlm_balanced_three_task_sample_long.csv"
RESULTS = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/zero_shot_vlm"
TASK_SCORE = {
    "T1_prevalent": "t1_current_ihd",
    "T2_incident_strict": "t2_new_ihd_5y",
    "T3_IHD_death_5y": "t3_death_5y_if_ihd",
}


def stratified_bootstrap(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(positive, size=len(positive), replace=True),
            rng.choice(negative, size=len(negative), replace=True),
        ])
        values.append(roc_auc_score(y[idx], score[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    prediction_files = sorted(args.results_dir.glob("*_ihd_three_stage_image_only_v2_predictions.csv"))
    output = {
        "protocol": {
            "cohort": "locked deterministic 1:1 case-control sample",
            "input": "de-identified fixed noisy style-4 ECG image only",
            "prompt_version": "ihd_three_stage_image_only_v2",
            "score_interpretation": "ordinal ranking score, not calibrated probability",
            "primary_metric": "AUROC with 2000 stratified bootstrap replicates",
            "auprc_calibration_reported": False,
        },
        "models": {},
    }
    summary_rows = []
    for pred_path in prediction_files:
        pred = pd.read_csv(pred_path)
        model = str(pred["model"].dropna().iloc[0]) if len(pred) else pred_path.name.split("_")[0]
        output["models"][model] = {}
        for task, score_col in TASK_SCORE.items():
            target = sample[sample["task"].eq(task)][["eid", "label"]]
            merged = target.merge(
                pred[["eid", score_col, "parse_ok", "range_clipped"]], on="eid", how="left"
            )
            valid = merged[score_col].notna() & merged["parse_ok"].eq(1)
            evaluated = merged[valid].copy()
            y = evaluated["label"].astype(int).to_numpy()
            score = evaluated[score_col].astype(float).to_numpy()
            can_evaluate = len(np.unique(y)) == 2
            if can_evaluate:
                auc = float(roc_auc_score(y, score))
                lo, hi = stratified_bootstrap(y, score, args.n_boot, args.seed + len(summary_rows))
            else:
                auc = lo = hi = float("nan")
            metrics = {
                "requested_n": int(len(merged)),
                "requested_positives": int(merged["label"].sum()),
                "valid_n": int(len(evaluated)),
                "valid_positives": int(y.sum()),
                "valid_negatives": int(len(y) - y.sum()),
                "parse_rate": float(valid.mean()),
                "range_clipped_rate": float(evaluated["range_clipped"].mean()),
                "unique_scores": int(evaluated[score_col].nunique()),
                "auroc": auc,
                "auroc_ci_low": lo,
                "auroc_ci_high": hi,
            }
            output["models"][model][task] = metrics
            summary_rows.append({"model": model, "task": task, **metrics})

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "zero_shot_vlm_balanced_metrics.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    pd.DataFrame(summary_rows).to_csv(
        args.results_dir / "zero_shot_vlm_balanced_summary.csv", index=False
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
