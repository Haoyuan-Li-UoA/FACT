#!/usr/bin/env python3
"""Screen handcrafted signal morphology features for AF-HF target design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_groups(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_auc(y: pd.Series, x: pd.Series) -> tuple[float, float, int]:
    mask = y.notna() & x.notna()
    yy = y[mask].astype(int)
    xx = x[mask].astype(float)
    if len(yy) == 0 or yy.nunique() < 2 or xx.nunique() < 2:
        return np.nan, np.nan, int(mask.sum())
    auc = roc_auc_score(yy, xx)
    auprc = average_precision_score(yy, xx)
    # Orientation-free AUROC helps identify useful targets whose high/low
    # direction is not predetermined.
    auc = max(float(auc), float(1.0 - auc))
    return auc, float(auprc), int(mask.sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="ecg-af-prognosis-AAAI-2027/configs/af_hf_experiment.json",
        type=Path,
    )
    parser.add_argument(
        "--out",
        default="ecg-af-prognosis-AAAI-2027/experiments/results/morphology_target_screen.csv",
        type=Path,
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    groups = load_groups(Path(cfg["outputs"]["feature_groups"]))
    df = pd.read_csv(cfg["outputs"]["manifest"])
    df = df[df[cfg["eligible"]] == 1].copy()
    y_col = cfg["target"]

    rows = []
    candidate_groups = [
        "morph_global_duration",
        "morph_rhythm",
        "morph_st_t",
        "morph_qrs_amp",
        "morph_p_wave",
        "morph_all",
    ]
    seen = set()
    for group in candidate_groups:
        for feat in groups.get(group, []):
            if feat in seen or feat not in df.columns:
                continue
            seen.add(feat)
            row = {"feature": feat, "group": group}
            for split in ["train", "val", "test"]:
                part = df[df["split"] == split]
                auc, auprc, n = safe_auc(part[y_col], part[feat])
                row[f"{split}_auroc_oriented"] = auc
                row[f"{split}_auprc_raw"] = auprc
                row[f"{split}_n"] = n
            row["mean_val_test_auroc"] = np.nanmean(
                [row["val_auroc_oriented"], row["test_auroc_oriented"]]
            )
            rows.append(row)

    out = pd.DataFrame(rows)
    out = out.sort_values(["mean_val_test_auroc", "test_auroc_oriented"], ascending=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote morphology target screen: {args.out}")
    print(out.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
