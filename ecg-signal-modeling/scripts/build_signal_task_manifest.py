#!/usr/bin/env python3
"""Build UKB ECG signal task manifest for ECGFounder baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--signal-manifest", default="ecg-signal-modeling/outputs/signal_data/ukb/manifest.csv")
    p.add_argument("--master-split", default="ecg-image-modeling/outputs/manifests/master_eid_split.csv")
    p.add_argument("--af-hf-pred", default="ecg-image-modeling/outputs/predictions/ecg_prognosis_af_5y_hf_stroke_bestpatch_frozen_predictions.csv")
    p.add_argument("--ihd-split", default="ukb_all/ihd_prognosis_stratified_split.csv")
    p.add_argument("--out", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    return p.parse_args()


def bool_to_int(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0}).fillna(0).astype(int)


def main() -> None:
    args = parse_args()
    signal = pd.read_csv(ROOT / args.signal_manifest)
    split = pd.read_csv(ROOT / args.master_split)
    af_hf = pd.read_csv(ROOT / args.af_hf_pred)
    ihd = pd.read_csv(ROOT / args.ihd_split)

    keep = [
        "dataset",
        "record_id",
        "sample_rate",
        "n_leads",
        "n_samples",
        "shard_path",
        "shard_index",
        "eid",
        "ecg_year",
        "ecg_month",
        "ecg_day",
    ]
    df = signal[keep].copy()
    df["eid"] = df["eid"].astype(int)
    df = df.merge(split, on="eid", how="inner")

    for col in ["eligible_AF_5y", "eligible_IHD_5y"]:
        df[col] = bool_to_int(df[col])
    for col in ["AF_5y", "IHD_5y", "AF", "IHD"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    af_hf = af_hf.rename(
        columns={
            "split": "af_hf_split",
            "hf_label": "AF_HF_5y",
            "hf_eligible": "eligible_AF_HF_5y",
        }
    )[["eid", "af_hf_split", "AF_HF_5y", "eligible_AF_HF_5y"]]
    ihd = ihd.rename(
        columns={
            "ihd_prognosis_split": "ihd_death_split",
            "IHD_ecg_prog_death_5y": "IHD_death_5y",
        }
    )[["eid", "ihd_death_split", "IHD_death_5y"]]
    ihd["eligible_IHD_death_5y"] = 1

    df = df.merge(af_hf, on="eid", how="left")
    df = df.merge(ihd, on="eid", how="left")
    df["AF_HF_5y"] = pd.to_numeric(df["AF_HF_5y"], errors="coerce")
    df["eligible_AF_HF_5y"] = pd.to_numeric(df["eligible_AF_HF_5y"], errors="coerce").fillna(0).astype(int)
    df["IHD_death_5y"] = pd.to_numeric(df["IHD_death_5y"], errors="coerce")
    df["eligible_IHD_death_5y"] = pd.to_numeric(df["eligible_IHD_death_5y"], errors="coerce").fillna(0).astype(int)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summary = {
        "n_rows": int(len(df)),
        "primary_split_counts": df["split"].value_counts(dropna=False).to_dict(),
        "af_hf_split_counts": df.loc[df["eligible_AF_HF_5y"] == 1, "af_hf_split"].value_counts(dropna=False).to_dict(),
        "ihd_death_split_counts": df.loc[df["eligible_IHD_death_5y"] == 1, "ihd_death_split"].value_counts(dropna=False).to_dict(),
        "positive_counts": {
            "AF_prevalent": int(df["AF"].sum()),
            "IHD_prevalent": int(df["IHD"].sum()),
            "AF_5y": int(df.loc[df["eligible_AF_5y"] == 1, "AF_5y"].sum()),
            "IHD_5y": int(df.loc[df["eligible_IHD_5y"] == 1, "IHD_5y"].sum()),
            "AF_HF_5y": int(df.loc[df["eligible_AF_HF_5y"] == 1, "AF_HF_5y"].sum()),
            "IHD_death_5y": int(df.loc[df["eligible_IHD_death_5y"] == 1, "IHD_death_5y"].sum()),
        },
    }
    (out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
