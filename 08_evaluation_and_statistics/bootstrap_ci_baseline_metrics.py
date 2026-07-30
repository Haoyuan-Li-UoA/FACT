#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : general-purpose statistical utility underlying the paper's
#                 bootstrap-CI reporting convention (Figure 3(b) "bootstrap
#                 95% CIs"; Experimental Setup, "All metrics are reported as
#                 the mean over five runs"). Not tied to one specific
#                 table/figure -- provides the stratified-bootstrap AUROC/
#                 AUPRC CI routine reused across the evaluation scripts in
#                 this directory.
# Checklist ref : 4.11 (variation/CI beyond point estimates), 4.12
#                 (statistical-significance methodology: percentile bootstrap
#                 CI, non-overlap with zero/each other as the significance
#                 criterion).
# =============================================================================
"""Bootstrap 95% CIs for the IHD-death baseline sweep (test split only).

Operates on experiments/results/ihd_death_baseline_predictions.csv, which is
already clean (image and signal scores share the canonical
ihd_prognosis_split, no leakage; see experiment_framework_status.md).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    aurocs, auprcs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, pp = y[idx], p[idx]
        if len(np.unique(yy)) < 2:
            continue
        aurocs.append(roc_auc_score(yy, pp))
        auprcs.append(average_precision_score(yy, pp))
    auroc_point = float(roc_auc_score(y, p))
    auprc_point = float(average_precision_score(y, p))
    return {
        "auroc": auroc_point,
        "auroc_ci_lo": float(np.percentile(aurocs, 2.5)) if aurocs else float("nan"),
        "auroc_ci_hi": float(np.percentile(aurocs, 97.5)) if aurocs else float("nan"),
        "auprc": auprc_point,
        "auprc_ci_lo": float(np.percentile(auprcs, 2.5)) if auprcs else float("nan"),
        "auprc_ci_hi": float(np.percentile(auprcs, 97.5)) if auprcs else float("nan"),
        "n_boot_valid": len(aurocs),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path,
                         default=Path("ecg-af-prognosis-AAAI-2027/experiments/results/ihd_death_baseline_predictions.csv"))
    parser.add_argument("--out", type=Path,
                         default=Path("ecg-af-prognosis-AAAI-2027/experiments/results/ihd_death_baseline_bootstrap_ci.csv"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    df = df[df["split"] == args.split]

    rows = []
    for model, part in df.groupby("model"):
        y = part["y_true"].to_numpy(int)
        p = part["y_prob"].to_numpy(float)
        if len(np.unique(y)) < 2:
            continue
        stats = bootstrap_ci(y, p, args.n_boot, args.seed)
        stats["model"] = model
        stats["n"] = len(y)
        stats["positives"] = int(y.sum())
        rows.append(stats)

    out = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    cols = ["model", "n", "positives", "auroc", "auroc_ci_lo", "auroc_ci_hi", "auprc", "auprc_ci_lo", "auprc_ci_hi", "n_boot_valid"]
    out = out[cols]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")
    with pd.option_context("display.width", 160, "display.max_columns", None):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
