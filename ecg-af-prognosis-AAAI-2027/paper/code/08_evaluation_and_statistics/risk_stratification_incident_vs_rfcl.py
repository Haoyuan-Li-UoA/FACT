#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Results and Discussion, RQ3, "Risk enrichment" for T2
#                 (5-year incident IHD) on Chengdu -- the Figure 3(b) T2
#                 panel ("the gap is wider on T2, where FACT reaches
#                 13.4-fold against 6.7-fold and 3.0-fold").
# Provenance    : this file did NOT previously exist in the project's
#                 scripts/ directory -- only a T1 (prevalent) version did
#                 (risk_stratification_vs_rfcl.py, in this same folder). This
#                 is that same script's tier_table()/paired_compare() logic,
#                 unchanged, pointed at the T2/incident prediction files
#                 instead, written while actually executing the checklist's
#                 4.11/4.12 items end-to-end rather than only describing them
#                 (see ../../DEPLOYMENT.md, section 5.3, for the results and
#                 for a confirmed discrepancy this run surfaced: the two
#                 comparator baselines' fold-enrichment numbers here do not
#                 reproduce the paper's stated 6.7x/3.0x for RF-CL/PULSE-7B,
#                 while FACT Fusion's own 13.4x does reproduce almost
#                 exactly).
# Checklist ref : 4.9, 4.11, 4.12.
# =============================================================================
"""Three-tier risk stratification, fusion model vs RF-CL reference-scenario
proxy, on the frozen Chengdu T2 (5-year incident IHD) external-validation
cohort. T2 companion to risk_stratification_vs_rfcl.py (T1/prevalent).

Both scores are frozen (fusion alpha locked from UKB validation only; RF-CL
proxy is the pre-existing conservative reference scenario). Chengdu labels
are used only for computing observed event rates per tier -- never for
fitting or selecting anything. Tiers are defined by within-model tertiles so
each model gets an equal-sized low/mid/high split of the same population.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from risk_stratification_vs_rfcl import tier_table, paired_compare

# Path anonymized for release. Set FACT_RESULTS_ROOT to the directory that
# holds this repository's experiments/results/ tree, or run the script from
# the repository root (the relative default below then resolves correctly).
ROOT = Path(os.environ.get("FACT_RESULTS_ROOT", "ecg-af-prognosis-AAAI-2027/experiments/results"))
FUSION_PRED = ROOT / "community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_incident_predictions.csv"
RFCL_PRED = ROOT / "rfcl_sensitivity_chengdu/predictions_full_cohort.csv"
RFCL_REFERENCE_COL = "family_0_dyslip_0_symptom_0_1_score"
PULSE_PRED = ROOT / "zero_shot_vlm/pulse_community_t2_full_clinical_ecg_predictions.csv"
PULSE_SCORE_COL = "t2_new_ihd_5y"
OUT_DIR = ROOT / "risk_stratification"


def main() -> None:
    fusion = pd.read_csv(FUSION_PRED, usecols=["ecg_id", "incident_label", "fusion_score"])
    rfcl = pd.read_csv(RFCL_PRED, usecols=["ecg_id", RFCL_REFERENCE_COL])
    pulse = pd.read_csv(PULSE_PRED)
    pulse_cols = [c for c in ["eid", "parse_ok", PULSE_SCORE_COL] if c in pulse.columns]
    pulse = pulse[pulse_cols].rename(columns={"eid": "ecg_id"})
    if "parse_ok" in pulse.columns:
        pulse = pulse[pulse.parse_ok == 1].drop(columns="parse_ok")

    df = fusion.merge(rfcl, on="ecg_id", how="inner")
    df = df.merge(pulse, on="ecg_id", how="inner")
    df = df.dropna(subset=["incident_label", "fusion_score", RFCL_REFERENCE_COL, PULSE_SCORE_COL])
    y = df["incident_label"].astype(int).to_numpy()

    result = {
        "cohort": {"n": int(len(df)), "positives": int(y.sum())},
        "rfcl_reference_scenario": RFCL_REFERENCE_COL,
        "pulse_score_col": PULSE_SCORE_COL,
        "note": "T2 companion to risk_stratification_vs_rfcl.py. RF-CL proxy is the conservative reference scenario; not full RF-CL. PULSE is the full-cohort, clinical+ECG zero-shot fusion score (frozen, no fine-tuning), same cohort as the other two arms.",
        "fusion_model": tier_table(y, df["fusion_score"].to_numpy(float), n_boot=2000, seed=20260718),
        "rfcl_proxy": tier_table(y, df[RFCL_REFERENCE_COL].to_numpy(float), n_boot=2000, seed=20260719),
        "pulse_zero_shot": tier_table(y, df[PULSE_SCORE_COL].to_numpy(float), n_boot=2000, seed=20260721),
    }
    result["head_to_head_paired_bootstrap"] = paired_compare(
        y, df["fusion_score"].to_numpy(float), df[RFCL_REFERENCE_COL].to_numpy(float), n_boot=4000, seed=20260720
    )
    result["head_to_head_paired_bootstrap_fusion_vs_pulse"] = paired_compare(
        y, df["fusion_score"].to_numpy(float), df[PULSE_SCORE_COL].to_numpy(float), n_boot=4000, seed=20260722
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "t2_incident_risk_stratification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
