#!/usr/bin/env python3
"""Build a matched UKB IHD-death image/signal experiment manifest.

Primary endpoint: IHD patients at/before ECG date -> all-cause death within
5 years. This mirrors the CODE-15% signal teacher label semantics (CODE-15%
only carries all-cause mortality follow-up), so the signal-to-image transfer
story does not need to be reframed as AF-specific.

The output is intentionally tabular. It supports quick upper-bound and
distillation-design experiments before adding a full image-student trainer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def normalize_id_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "eid" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "eid"})
    if "eid" in df.columns:
        df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    return df


def pick_score_column(df: pd.DataFrame, preferred: Iterable[str]) -> str | None:
    for col in preferred:
        if col in df.columns:
            return col
    candidates = [
        c
        for c in df.columns
        if c.lower() in {"score", "prob", "y_prob", "y_pred"}
        or c.lower().endswith("_score")
        or c.lower().endswith("_prob")
    ]
    return candidates[0] if candidates else None


def load_signal_prediction(name: str, path: str | Path) -> Tuple[pd.DataFrame | None, dict]:
    report = {"name": name, "path": str(path), "status": "loaded"}
    if not Path(path).exists():
        report["status"] = "missing"
        return None, report
    df = normalize_id_column(read_csv(path))
    if "eid" not in df.columns:
        report["status"] = "no_eid_column"
        report["columns"] = list(df.columns)
        return None, report
    score_col = pick_score_column(
        df,
        preferred=[
            "IHD_death_5y_score",
            "death_score",
            "y_prob",
            "y_pred",
            "score",
        ],
    )
    if score_col is None:
        report["status"] = "no_score_column"
        report["columns"] = list(df.columns)
        return None, report
    out = df[["eid", score_col]].dropna(subset=["eid"]).copy()
    out = out.rename(columns={score_col: f"sigscore_{name}"})
    out = out.drop_duplicates("eid")
    report["n_rows"] = int(len(out))
    report["score_col"] = score_col
    return out, report


def classify_handcrafted_columns(cols: Iterable[str]) -> Dict[str, List[str]]:
    excluded = {
        "eid",
        "instance",
        "qc_strip_available",
        "qc_lead_count",
        "qc_baseline_rms",
        "qc_noise_rms",
        "qc_clip_fraction",
        "qc_lead_signal_std",
    }
    groups: Dict[str, List[str]] = {
        "image_score": ["death_score"],
        "image_score_adverse": ["adverse_score"],
        "image_score_adverse_or_death": ["adverse_or_death_score"],
        "signal_scores": [],
        "signal_scores_code15_pretrained": [],
        "signal_scores_no_code15": [],
        "morph_global_duration": [],
        "morph_rhythm": [],
        "morph_st_t": [],
        "morph_qrs_amp": [],
        "morph_p_wave": [],
        "morph_area_slope": [],
        "morph_territory": [],
        "morph_all": [],
        "qc": [],
    }
    for col in cols:
        if col in excluded:
            if col.startswith("qc_"):
                groups["qc"].append(col)
            continue
        if col.startswith("sigscore_"):
            groups["signal_scores"].append(col)
            if "code15" in col.lower():
                groups["signal_scores_code15_pretrained"].append(col)
            else:
                groups["signal_scores_no_code15"].append(col)
            continue
        if col.startswith("rhythm_"):
            groups["morph_rhythm"].append(col)
        elif col.startswith("global_"):
            groups["morph_global_duration"].append(col)
        elif "_ST" in col or "_T_" in col or col.endswith("_T_abs") or "T_inversion" in col:
            groups["morph_st_t"].append(col)
        elif "_Q_" in col or "_R_" in col or "_S_" in col or "R_progression" in col:
            groups["morph_qrs_amp"].append(col)
        elif "_P_" in col:
            groups["morph_p_wave"].append(col)
        elif "area" in col or "slope" in col:
            groups["morph_area_slope"].append(col)
        elif any(col.startswith(prefix) for prefix in ("inferior_", "lateral_", "anterior_", "precordial_")):
            groups["morph_territory"].append(col)

    morph_parts = [
        "morph_global_duration",
        "morph_rhythm",
        "morph_st_t",
        "morph_qrs_amp",
        "morph_p_wave",
        "morph_area_slope",
        "morph_territory",
    ]
    seen = set()
    for group in morph_parts:
        for col in groups[group]:
            if col not in seen:
                groups["morph_all"].append(col)
                seen.add(col)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="ecg-af-prognosis-AAAI-2027/configs/ihd_death_experiment.json",
        type=Path,
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    out_manifest = Path(cfg["outputs"]["manifest"])
    out_groups = Path(cfg["outputs"]["feature_groups"])
    out_report = Path(cfg["outputs"]["build_report"])
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_groups.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {"inputs": cfg["paths"], "signal_prediction_files": []}

    image = normalize_id_column(read_csv(cfg["paths"]["image_predictions"]))
    base_cols = [
        "eid",
        "split",
        "death_score",
        "death_label",
        "death_eligible",
        "adverse_score",
        "adverse_label",
        "adverse_eligible",
        "adverse_or_death_score",
        "adverse_or_death_label",
        "adverse_or_death_eligible",
    ]
    missing_base = [c for c in base_cols if c not in image.columns]
    if missing_base:
        # Adapter for ecg-image-modeling/outputs/code15_ukb_finetune/*/predictions.csv
        # schema: eid, label, score, image_rows, split, task (death-only, no
        # adverse endpoint, already eligibility-filtered).
        if {"score", "label", "split"}.issubset(image.columns):
            image = image.drop_duplicates("eid").copy()
            image["death_score"] = image["score"]
            image["death_label"] = image["label"]
            image["death_eligible"] = 1
            image["adverse_score"] = np.nan
            image["adverse_label"] = np.nan
            image["adverse_eligible"] = 0
            image["adverse_or_death_score"] = np.nan
            image["adverse_or_death_label"] = np.nan
            image["adverse_or_death_eligible"] = 0
            missing_base = [c for c in base_cols if c not in image.columns]
        if missing_base:
            raise ValueError(f"Image prediction file missing columns: {missing_base}")
    df = image[base_cols].copy()
    df = df.drop_duplicates("eid")
    report["image_rows"] = int(len(df))

    signal_manifest_path = cfg["paths"].get("signal_manifest")
    if signal_manifest_path and Path(signal_manifest_path).exists():
        sigman = normalize_id_column(read_csv(signal_manifest_path))
        keep = [
            c
            for c in [
                "eid",
                "record_id",
                "sample_rate",
                "n_leads",
                "n_samples",
                "shard_path",
                "shard_index",
                "ihd_death_split",
                "IHD_death_5y",
                "eligible_IHD_death_5y",
            ]
            if c in sigman.columns
        ]
        sigman = sigman[keep].drop_duplicates("eid")
        df = df.merge(sigman, on="eid", how="left")
        report["signal_manifest_rows"] = int(len(sigman))
        report["signal_manifest_matched_rows"] = int(df["record_id"].notna().sum()) if "record_id" in df.columns else 0

    for name, path in cfg.get("signal_prediction_files", {}).items():
        pred, pred_report = load_signal_prediction(name, path)
        report["signal_prediction_files"].append(pred_report)
        if pred is not None:
            df = df.merge(pred, on="eid", how="left")

    handcrafted_path = cfg["paths"].get("handcrafted_features")
    if handcrafted_path and Path(handcrafted_path).exists():
        hc = normalize_id_column(read_csv(handcrafted_path))
        if "instance" in hc.columns:
            hc = hc.sort_values(["eid", "instance"]).drop_duplicates("eid", keep="first")
        else:
            hc = hc.drop_duplicates("eid")
        hc_cols = [c for c in hc.columns if c != "instance"]
        df = df.merge(hc[hc_cols], on="eid", how="left")
        report["handcrafted_rows"] = int(len(hc))
        report["handcrafted_matched_rows"] = int(df["global_QRS_s"].notna().sum()) if "global_QRS_s" in df.columns else 0

    score_cols = [c for c in df.columns if c.startswith("sigscore_")]
    groups = classify_handcrafted_columns(df.columns)
    groups["signal_scores"] = score_cols
    groups["image_plus_signal_scores"] = groups["image_score"] + groups["signal_scores"]
    groups["image_plus_signal_scores_code15_pretrained"] = groups["image_score"] + groups["signal_scores_code15_pretrained"]
    groups["image_plus_morph_all"] = groups["image_score"] + groups["morph_all"]
    groups["image_plus_signal_scores_plus_morph_all"] = (
        groups["image_score"] + groups["signal_scores"] + groups["morph_all"]
    )

    # Coerce numeric feature columns without touching metadata.
    for col in df.columns:
        if col not in {"split", "ihd_death_split", "shard_path"}:
            try:
                df[col] = pd.to_numeric(df[col], errors="raise")
            except (TypeError, ValueError):
                pass

    report["final_rows"] = int(len(df))
    report["eligible_death_rows"] = int((df["death_eligible"] == 1).sum())
    report["death_positives"] = int(((df["death_eligible"] == 1) & (df["death_label"] == 1)).sum())
    report["split_counts"] = df.groupby("split").size().to_dict()
    report["feature_group_sizes"] = {k: len(v) for k, v in groups.items()}

    df.to_csv(out_manifest, index=False)
    with out_groups.open("w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2)
    with out_report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote manifest: {out_manifest} ({len(df)} rows)")
    print(f"Wrote feature groups: {out_groups}")
    print(f"Wrote report: {out_report}")


if __name__ == "__main__":
    main()
