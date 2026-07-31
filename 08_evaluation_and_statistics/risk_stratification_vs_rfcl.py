#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Results and Discussion, RQ3, "Risk enrichment" -- "the ratio
#                 of observed event rates between the highest-risk 5% group
#                 and the lowest-risk tercile" (Experimental design), plotted
#                 in Figure 3(b) with bootstrap 95% CIs (e.g. external community T1:
#                 8.7-fold). The `top5pct_vs_healthy_tier["fold"]` output of
#                 tier_table(), with bootstrap_ratio_ci() for its CI, IS that
#                 exact Figure 3(b) quantity.
# Scope caveat  : the three-tier `high_vs_low_gradient` output this script
#                 also computes is a superset analysis not plotted as such in
#                 the submitted paper (Figure 3(b) uses the top-5%-vs-tercile
#                 comparison specifically, not a 3-tier gradient table).
# Checklist ref : 4.9 (risk-enrichment metric definition and motivation),
#                 4.11/4.12 (bootstrap CI on the fold-enrichment estimate).
# =============================================================================
"""Three-tier risk stratification, fusion model vs RF-CL reference-scenario
proxy, on the frozen external community external-validation cohort.

Both scores are frozen (fusion alpha locked from UKB validation only; RF-CL
proxy is the pre-existing conservative reference scenario). external community labels
are used only for computing observed event rates per tier -- never for
fitting or selecting anything. Tiers are defined by within-model tertiles so
each model gets an equal-sized low/mid/high split of the same population.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Path anonymized for release. Set FACT_RESULTS_ROOT to the directory that
# holds this repository's experiments/results/ tree, or run the script from
# the repository root (the relative default below then resolves correctly).
ROOT = Path(os.environ.get("FACT_RESULTS_ROOT", "ecg-af-prognosis-AAAI-2027/experiments/results"))
FUSION_PRED = ROOT / "community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_prevalent_predictions.csv"
RFCL_PRED = ROOT / "rfcl_sensitivity_external_community/predictions_full_cohort.csv"
RFCL_REFERENCE_COL = "family_0_dyslip_0_symptom_0_1_score"
PULSE_PRED = ROOT / "zero_shot_vlm/pulse_community_t1_full_clinical_ecg_predictions.csv"
PULSE_SCORE_COL = "t1_current_ihd"
OUT_DIR = ROOT / "risk_stratification"


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_ratio_ci(y: np.ndarray, tier: np.ndarray, hi: str, lo: str, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    ratios = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, tb = y[idx], tier[idx]
        hi_rate = yb[tb == hi].mean() if (tb == hi).any() else np.nan
        lo_rate = yb[tb == lo].mean() if (tb == lo).any() else np.nan
        if lo_rate and lo_rate > 0 and np.isfinite(hi_rate) and np.isfinite(lo_rate):
            ratios.append(hi_rate / lo_rate)
    ratios = np.array(ratios)
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot_valid": 0}
    return {
        "ci_low": float(np.percentile(ratios, 2.5)),
        "ci_high": float(np.percentile(ratios, 97.5)),
        "n_boot_valid": int(len(ratios)),
    }


def tier_table(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> dict:
    q1, q2 = np.percentile(score, [100 / 3, 200 / 3])
    tier = np.where(score <= q1, "low", np.where(score <= q2, "mid", "high"))
    rows = {}
    for t in ("low", "mid", "high"):
        yt = y[tier == t]
        lo, hi = bootstrap_ci(yt.astype(float), n_boot, seed)
        rows[t] = {"n": int(len(yt)), "events": int(yt.sum()), "rate": float(yt.mean()), "rate_ci_low": lo, "rate_ci_high": hi}
    gradient = bootstrap_ratio_ci(y, tier, "high", "low", n_boot, seed + 1)
    gradient["point"] = rows["high"]["rate"] / rows["low"]["rate"] if rows["low"]["rate"] > 0 else float("nan")

    # Top-5% (highest score) vs bottom-tertile ("healthy reference") fold difference
    k = max(1, int(round(len(y) * 0.05)))
    order = np.argsort(-score)
    top5_rate = float(y[order[:k]].mean())
    healthy_mask = tier == "low"
    fold_rng = np.random.default_rng(seed + 2)
    fold_samples = []
    for _ in range(n_boot):
        idx = fold_rng.integers(0, len(y), len(y))
        yb, sb = y[idx], score[idx]
        ob = np.argsort(-sb)
        kb = max(1, int(round(len(yb) * 0.05)))
        t5 = yb[ob[:kb]].mean()
        q1b = np.percentile(sb, 100 / 3)
        healthy = yb[sb <= q1b]
        hr = healthy.mean() if len(healthy) and healthy.mean() > 0 else np.nan
        if np.isfinite(hr) and hr > 0 and np.isfinite(t5):
            fold_samples.append(t5 / hr)
    fold_samples = np.array(fold_samples)
    fold_samples = fold_samples[np.isfinite(fold_samples)]
    top5_vs_healthy = {
        "top5pct_rate": top5_rate,
        "healthy_tier_rate": rows["low"]["rate"],
        "fold": (top5_rate / rows["low"]["rate"]) if rows["low"]["rate"] > 0 else float("nan"),
        "fold_ci_low": float(np.percentile(fold_samples, 2.5)) if len(fold_samples) else float("nan"),
        "fold_ci_high": float(np.percentile(fold_samples, 97.5)) if len(fold_samples) else float("nan"),
    }
    return {"tiers": rows, "high_vs_low_gradient": {**gradient, "point": gradient["point"]}, "top5pct_vs_healthy_tier": top5_vs_healthy}


def _single_gradient(yb: np.ndarray, sb: np.ndarray) -> tuple[float, float]:
    """Return (high/low tertile-rate gradient, top5%/low-tertile fold) for one resample."""
    q1, q2 = np.percentile(sb, [100 / 3, 200 / 3])
    tier = np.where(sb <= q1, "low", np.where(sb <= q2, "mid", "high"))
    low_rate = yb[tier == "low"].mean() if (tier == "low").any() else np.nan
    high_rate = yb[tier == "high"].mean() if (tier == "high").any() else np.nan
    grad = high_rate / low_rate if (low_rate and low_rate > 0) else np.nan
    order = np.argsort(-sb)
    k = max(1, int(round(len(yb) * 0.05)))
    top5_rate = yb[order[:k]].mean()
    fold = top5_rate / low_rate if (low_rate and low_rate > 0) else np.nan
    return grad, fold


def paired_compare(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, n_boot: int, seed: int) -> dict:
    """Paired bootstrap (same resampled subjects score both models) testing whether the
    fusion model's stratification gradient / top5-fold genuinely exceeds RF-CL's, not just
    each individually exceeding 1.0."""
    rng = np.random.default_rng(seed)
    n = len(y)
    grad_deltas, fold_deltas = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        ga, fa = _single_gradient(yb, score_a[idx])
        gb, fb = _single_gradient(yb, score_b[idx])
        if np.isfinite(ga) and np.isfinite(gb):
            grad_deltas.append(ga - gb)
        if np.isfinite(fa) and np.isfinite(fb):
            fold_deltas.append(fa - fb)
    grad_deltas = np.array(grad_deltas)
    fold_deltas = np.array(fold_deltas)
    return {
        "gradient_delta_fusion_minus_rfcl": {
            "mean": float(grad_deltas.mean()) if len(grad_deltas) else float("nan"),
            "ci_low": float(np.percentile(grad_deltas, 2.5)) if len(grad_deltas) else float("nan"),
            "ci_high": float(np.percentile(grad_deltas, 97.5)) if len(grad_deltas) else float("nan"),
            "excludes_zero": bool(len(grad_deltas) and (np.percentile(grad_deltas, 2.5) > 0 or np.percentile(grad_deltas, 97.5) < 0)),
        },
        "top5_fold_delta_fusion_minus_rfcl": {
            "mean": float(fold_deltas.mean()) if len(fold_deltas) else float("nan"),
            "ci_low": float(np.percentile(fold_deltas, 2.5)) if len(fold_deltas) else float("nan"),
            "ci_high": float(np.percentile(fold_deltas, 97.5)) if len(fold_deltas) else float("nan"),
            "excludes_zero": bool(len(fold_deltas) and (np.percentile(fold_deltas, 2.5) > 0 or np.percentile(fold_deltas, 97.5) < 0)),
        },
    }


def main() -> None:
    fusion = pd.read_csv(FUSION_PRED, usecols=["ecg_id", "prevalent_label", "fusion_score"])
    rfcl = pd.read_csv(RFCL_PRED, usecols=["ecg_id", RFCL_REFERENCE_COL])
    pulse = pd.read_csv(PULSE_PRED, usecols=["eid", "parse_ok", PULSE_SCORE_COL]).rename(columns={"eid": "ecg_id"})
    pulse = pulse[pulse.parse_ok == 1].drop(columns="parse_ok")

    df = fusion.merge(rfcl, on="ecg_id", how="inner", validate="one_to_one")
    df = df.merge(pulse, on="ecg_id", how="inner", validate="one_to_one")
    df = df.dropna(subset=["prevalent_label", "fusion_score", RFCL_REFERENCE_COL, PULSE_SCORE_COL])
    y = df["prevalent_label"].astype(int).to_numpy()

    result = {
        "cohort": {"n": int(len(df)), "positives": int(y.sum())},
        "rfcl_reference_scenario": RFCL_REFERENCE_COL,
        "pulse_score_col": PULSE_SCORE_COL,
        "note": "RF-CL proxy is the conservative reference scenario (missing symptom class / family history / dyslipidemia grade approximated as absent); not full RF-CL. PULSE is the full-cohort, clinical+ECG zero-shot fusion score (frozen, no fine-tuning), same cohort as the other two arms.",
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
    (OUT_DIR / "t1_prevalent_risk_stratification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
