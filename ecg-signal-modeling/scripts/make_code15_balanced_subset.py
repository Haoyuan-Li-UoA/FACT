#!/usr/bin/env python3
"""Build a reproducible balanced CODE-15% subset for quick probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "features"
SIGNAL_MANIFEST = ROOT / "ecg-signal-modeling" / "outputs" / "signal_data" / "code15" / "manifest.csv"
HC_PATH = FEAT_DIR / "code15" / "handcrafted_curated.csv"
LABEL_PATH = ROOT / "external_data" / "code15_manifests" / "code15_task1_current_ecg_diagnosis_recovered_manifest.csv"
LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF", "normal_ecg"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--per-label", type=int, default=3000, help="Target positives per label across train/val/test.")
    p.add_argument("--controls-per-split", type=int, default=1500, help="Extra all-diagnosis-negative controls per split.")
    p.add_argument("--seed", type=int, default=20260629)
    p.add_argument("--out", default=str(FEAT_DIR / "code15" / "balanced_probe_ids.csv"))
    return p.parse_args()


def sample_ids(df: pd.DataFrame, n: int, rng: np.random.Generator) -> list[str]:
    if n <= 0 or df.empty:
        return []
    picked = rng.choice(df["record_id"].to_numpy(), size=min(n, len(df)), replace=False)
    return [str(x) for x in picked]


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    labels = pd.read_csv(LABEL_PATH, usecols=["exam_id", "split", *LABELS])
    labels["record_id"] = labels["exam_id"].astype(str)
    for lab in LABELS:
        labels[lab] = labels[lab].astype(bool).astype(int)

    available = set(pd.read_csv(SIGNAL_MANIFEST, usecols=["record_id"])["record_id"].astype(str))
    available &= set(pd.read_csv(HC_PATH, usecols=["record_id"])["record_id"].astype(str))
    labels = labels[labels["record_id"].isin(available)].copy()

    split_frac = {"train": 0.6, "val": 0.2, "test": 0.2}
    selected: set[str] = set()
    strata_rows = []

    for lab in LABELS:
        for split, frac in split_frac.items():
            n = int(round(args.per_label * frac))
            part = labels[(labels["split"] == split) & (labels[lab] == 1)]
            ids = sample_ids(part, n, rng)
            selected.update(ids)
            strata_rows.append({"stratum": f"{lab}_pos", "label": lab, "split": split, "target_n": n, "sampled_n": len(ids)})

    disease_cols = [lab for lab in LABELS if lab != "normal_ecg"]
    control_mask = labels[disease_cols].sum(axis=1) == 0
    for split in split_frac:
        part = labels[(labels["split"] == split) & control_mask]
        ids = sample_ids(part, args.controls_per_split, rng)
        selected.update(ids)
        strata_rows.append(
            {
                "stratum": "all_diagnosis_negative_control",
                "label": "",
                "split": split,
                "target_n": args.controls_per_split,
                "sampled_n": len(ids),
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subset = labels[labels["record_id"].isin(selected)].copy()
    subset = subset.sort_values(["split", "record_id"]).reset_index(drop=True)
    subset[["record_id", "exam_id", "split", *LABELS]].to_csv(out, index=False)

    summary = {
        "out": str(out),
        "seed": args.seed,
        "per_label": args.per_label,
        "controls_per_split": args.controls_per_split,
        "n": int(len(subset)),
        "split_counts": subset["split"].value_counts().sort_index().to_dict(),
        "label_counts": {lab: int(subset[lab].sum()) for lab in LABELS},
        "strata": strata_rows,
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
