#!/usr/bin/env python3
"""Compute derived/composite ECG features from per-lead amplitude measurements.

Adds clinically-motivated composite indices missing from the base 385-feature set:
  1.  Cornell LVH index:      |S_V3| + R_aVL          (mV)
  2.  Sokolow-Lyon LVH index: |S_V1| + R_V5           (mV)
  3.  Q/R amplitude ratio per lead                     (dimensionless)
  4.  Pathological Q count per territory (Q/R > 0.25)
  5.  Frontal QRS axis (degrees) + LAD/RAD flags
  6.  R wave progression features (V4/V1 ratio, PRWP flag)
  7.  aVR ST changes (left main / 3-vessel indicator)
  8.  ST depression load: count of leads depressed ≥ 0.5mm / 1mm
  9.  Worst (minimum) ST80 across all leads
  10. Anterior T wave inversion count + sum
  11. Inferior T wave inversion count + sum
  12. QTc spread across three correction formulas

Output: handcrafted_curated_plus.csv (original columns + ~40 new comp_* columns)

Usage:
  python compute_composite_ecg_features.py
  python compute_composite_ecg_features.py --input path/to/features.csv --output path/to/out.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT  = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "features" / "ukb"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def add_composite_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── 1. LVH indices ──────────────────────────────────────────────────────
    # Cornell:      |S_V3| + R_aVL  (>2.8 mV men, >2.0 mV women)
    df["comp_cornell_lvh"]    = df["V3_S_neg"].abs() + df["aVL_R_pos"]
    # Sokolow-Lyon: |S_V1| + R_V5  (>3.5 mV)
    df["comp_sokolow_lyon"]   = df["V1_S_neg"].abs() + df["V5_R_pos"]
    # Binary flags (sex-agnostic: use lower threshold 2.0 mV to be inclusive)
    df["comp_cornell_lvh_hi"] = (df["comp_cornell_lvh"] > 2.0).astype(float)
    df["comp_sokolow_lvh_hi"] = (df["comp_sokolow_lyon"] > 3.5).astype(float)

    # ── 2. Q/R amplitude ratio per lead ─────────────────────────────────────
    # Q_neg stored as negative → abs gives amplitude; R_pos already positive.
    # Set NaN when R < 0.05 mV (flat lead, ratio undefined).
    for lead in LEADS:
        q = df[f"{lead}_Q_neg"].abs()
        r = df[f"{lead}_R_pos"]
        df[f"comp_{lead}_QR_ratio"] = np.where(r > 0.05, q / r, np.nan)

    # ── 3. Pathological Q wave count per territory (Q/R > 0.25) ────────────
    def _pathQ_count(leads):
        cols = [f"comp_{l}_QR_ratio" for l in leads]
        return (df[cols].fillna(0) > 0.25).sum(axis=1).astype(float)

    # V1/V2 have naturally large Q/S in normal subjects; only V3/V4 meaningful
    df["comp_pathQ_anterior_n"] = _pathQ_count(["V3", "V4"])
    df["comp_pathQ_inferior_n"] = _pathQ_count(["II", "aVF"])   # exclude III (high false positive)
    df["comp_pathQ_lateral_n"]  = _pathQ_count(["I", "aVL", "V5", "V6"])
    df["comp_pathQ_any"]        = (
        (df["comp_pathQ_anterior_n"] >= 1) |
        (df["comp_pathQ_inferior_n"] >= 2) |
        (df["comp_pathQ_lateral_n"]  >= 2)
    ).astype(float)

    # ── 4. Frontal QRS axis ─────────────────────────────────────────────────
    # Net QRS amplitude = R + S + Q (S and Q are stored negative, so summing
    # effectively subtracts them from R).
    net_I   = df["I_R_pos"]   + df["I_S_neg"]   + df["I_Q_neg"]
    net_aVF = df["aVF_R_pos"] + df["aVF_S_neg"] + df["aVF_Q_neg"]
    df["comp_qrs_axis_deg"]  = np.degrees(np.arctan2(net_aVF, net_I))
    df["comp_left_axis_dev"] = (df["comp_qrs_axis_deg"] < -30).astype(float)
    df["comp_right_axis_dev"]= (df["comp_qrs_axis_deg"] >  90).astype(float)
    # Extreme LAD (< -45°): more specific for LBBB / fascicular block
    df["comp_extreme_lad"]   = (df["comp_qrs_axis_deg"] < -45).astype(float)

    # ── 5. R wave progression ────────────────────────────────────────────────
    # Normal: R_V1 < R_V2 < R_V3 < R_V4
    v1r, v2r, v3r, v4r = df["V1_R_pos"], df["V2_R_pos"], df["V3_R_pos"], df["V4_R_pos"]
    # Ratio V4/V1: < 1 suggests reversed progression
    df["comp_R_V4_V1_ratio"]    = np.where(v1r > 0.05, v4r / v1r, np.nan)
    # PRWP flag: V3 R < 3 mm (0.3 mV) — common diagnostic threshold
    df["comp_PRWP_v3lt3mm"]     = (v3r < 0.3).astype(float)
    # Strict PRWP: V3 R < V1 R (regression instead of progression)
    df["comp_PRWP_regression"]  = (v3r < v1r).astype(float)
    # Delta R V1→V4 (should be positive; negative = abnormal)
    df["comp_delta_R_v1_to_v4"] = v4r - v1r

    # ── 6. aVR ST changes (global ischaemia indicator) ───────────────────────
    # Positive aVR STJ = elevation in aVR (left main / 3-vessel pattern)
    df["comp_aVR_STJ_pos"]       = df["aVR_STJ"].clip(lower=0)
    df["comp_aVR_ST80_pos"]      = df["aVR_ST80"].clip(lower=0)
    df["comp_aVR_ST_elev_1mm"]   = (df["aVR_STJ"] > 0.1).astype(float)

    # ── 7. ST depression load ────────────────────────────────────────────────
    st80_cols = [f"{l}_ST80" for l in LEADS]
    st80      = df[st80_cols]
    df["comp_min_ST80"]              = st80.min(axis=1)
    df["comp_n_ST80_dep_05mm"]       = (st80 < -0.05).sum(axis=1).astype(float)
    df["comp_n_ST80_dep_1mm"]        = (st80 < -0.10).sum(axis=1).astype(float)
    # Territory-specific min ST80
    df["comp_min_ST80_anterior"]     = df[["V1_ST80","V2_ST80","V3_ST80","V4_ST80"]].min(axis=1)
    df["comp_min_ST80_inferior"]     = df[["II_ST80","III_ST80","aVF_ST80"]].min(axis=1)
    df["comp_min_ST80_lateral"]      = df[["I_ST80","aVL_ST80","V5_ST80","V6_ST80"]].min(axis=1)

    # ── 8. T wave inversion load ─────────────────────────────────────────────
    # T_neg column stores negative T amplitude (already negative when inverted)
    # Inversion criterion: |T_neg| > 0.05 mV (0.5 mm)
    t_ant = [f"{l}_T_neg" for l in ["V1","V2","V3","V4"]]
    t_inf = [f"{l}_T_neg" for l in ["II","III","aVF"]]
    t_lat = [f"{l}_T_neg" for l in ["I","aVL","V5","V6"]]

    df["comp_T_inv_ant_n"]   = (df[t_ant].abs() > 0.05).sum(axis=1).astype(float)
    df["comp_T_inv_ant_sum"] = df[t_ant].abs().sum(axis=1)
    df["comp_T_inv_inf_n"]   = (df[t_inf].abs() > 0.05).sum(axis=1).astype(float)
    df["comp_T_inv_inf_sum"] = df[t_inf].abs().sum(axis=1)
    df["comp_T_inv_lat_n"]   = (df[t_lat].abs() > 0.05).sum(axis=1).astype(float)
    df["comp_T_inv_total_n"] = df["comp_T_inv_ant_n"] + df["comp_T_inv_inf_n"] + df["comp_T_inv_lat_n"]

    # ── 9. QTc spread (proxy for QT dispersion) ─────────────────────────────
    qtc_cols = ["global_QTc_Bazett", "global_QTc_Fridericia", "global_QTc_Framingham"]
    df["comp_QTc_max"]    = df[qtc_cols].max(axis=1)
    df["comp_QTc_spread"] = df[qtc_cols].max(axis=1) - df[qtc_cols].min(axis=1)

    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input",  default=str(FEAT_DIR / "handcrafted_curated.csv"))
    p.add_argument("--output", default=str(FEAT_DIR / "handcrafted_curated_plus.csv"))
    args = p.parse_args()

    print(f"Loading {args.input} ...", flush=True)
    df = pd.read_csv(args.input, low_memory=False)
    n_orig = len(df.columns)
    print(f"  {len(df):,} rows × {n_orig} columns", flush=True)

    df = add_composite_features(df)
    n_new = len(df.columns) - n_orig
    new_cols = [c for c in df.columns if c.startswith("comp_")]
    print(f"  Added {n_new} composite features:", flush=True)
    for c in new_cols:
        v = df[c].dropna()
        print(f"    {c:40s}: median={v.median():.4f}  nan={df[c].isna().sum()}", flush=True)

    print(f"\nSaving to {args.output} ...", flush=True)
    df.to_csv(args.output, index=False)
    print(f"Done. {len(df):,} rows × {len(df.columns)} columns", flush=True)


if __name__ == "__main__":
    main()
