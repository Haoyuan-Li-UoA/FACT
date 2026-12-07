#!/usr/bin/env python3
"""Aggregate the 5-seed G1 (UKB-only, no CODE pretraining) vs G3 (CODE-15%
pretrain -> UKB fine-tune) IHD-death-5y prognosis runs.

Reports two complementary uncertainty views, both needed:
  1. Seed-to-seed spread of the single test AUROC per seed (mean +/- SD across
     5 independent trainings) -- this is what "single run variance under 14
     events" was actually asking about: does the reported number depend on
     which random seed you happened to use.
  2. A combined seed + test-set-sampling bootstrap CI: for each seed's saved
     per-person predictions, bootstrap-resample the test set and compute
     AUROC; pool all (seed x bootstrap-draw) samples into one distribution.
     This is the fullest honest uncertainty estimate available from 5 runs on
     a 161-person/13-event test set, combining "which seed" and "which 13
     people happened to be events" variability.

Cohort caveat that must travel with every number here: this re-run uses a
rebuilt, single-image-per-eid feature cache covering 1,070/1,137 (94%) of the
original IHD-death-5y stratified cohort (67 people's rendered images no
longer exist on disk) -- so these are not byte-identical reproductions of the
original single-run G1=0.508 / G3=0.757 headline numbers, but a methodologically
faithful re-run (same architecture, same hyperparameters, same split logic)
on a near-identical cohort, now with proper seed variance accounted for.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("__FACT_ROOT__")
G1_PRED_DIR = ROOT / "ecg-image-modeling/outputs/predictions"
G3_PRED_DIR = ROOT / "modeling/outputs/code15_ukb_finetune"
SEEDS = [1, 2, 3, 4, 5]
N_BOOT_PER_SEED = 2000


def g1_test_scores(seed: int) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(G1_PRED_DIR / f"g1_ihd_death_5y_seed{seed}_predictions.csv")
    df = df[df["split"] == "test"]
    y = df["death_label"].astype(int).to_numpy()
    s = df["death_score"].to_numpy(float)
    return y, s


def g3_test_scores(seed: int) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(G3_PRED_DIR / f"g3_ihd_death_5y_seed{seed}" / "predictions.csv")
    df = df[df["split"] == "test"]
    y = df["label"].astype(int).to_numpy()
    s = df["score"].to_numpy(float)
    return y, s


def per_seed_auroc_and_pooled_bootstrap(loader, label: str) -> dict:
    per_seed = []
    pooled_bootstrap = []
    for i, seed in enumerate(SEEDS):
        y, s = loader(seed)
        auc = float(roc_auc_score(y, s))
        per_seed.append({"seed": seed, "test_auroc": auc, "n": int(len(y)), "positives": int(y.sum())})
        rng = np.random.default_rng(1000 * seed + i)
        n = len(y)
        for _ in range(N_BOOT_PER_SEED):
            idx = rng.integers(0, n, n)
            if len(np.unique(y[idx])) == 2:
                pooled_bootstrap.append(roc_auc_score(y[idx], s[idx]))
    aurocs = np.array([r["test_auroc"] for r in per_seed])
    pooled = np.array(pooled_bootstrap)
    return {
        "label": label,
        "per_seed": per_seed,
        "seed_mean": float(aurocs.mean()),
        "seed_std": float(aurocs.std(ddof=1)),
        "seed_min": float(aurocs.min()),
        "seed_max": float(aurocs.max()),
        "combined_seed_and_bootstrap_ci": {
            "n_samples": int(len(pooled)),
            "ci_low": float(np.percentile(pooled, 2.5)),
            "ci_high": float(np.percentile(pooled, 97.5)),
            "median": float(np.median(pooled)),
        },
    }


def paired_style_diff_test(g1_res: dict, g3_res: dict, n_boot: int = 20000, seed: int = 7) -> dict:
    """Bootstrap the difference in seed-mean AUROC (G3 - G1) by resampling
    which 5 seeds' results to average, independently for each arm."""
    rng = np.random.default_rng(seed)
    g1_vals = np.array([r["test_auroc"] for r in g1_res["per_seed"]])
    g3_vals = np.array([r["test_auroc"] for r in g3_res["per_seed"]])
    deltas = []
    for _ in range(n_boot):
        g1_sample = rng.choice(g1_vals, size=len(g1_vals), replace=True).mean()
        g3_sample = rng.choice(g3_vals, size=len(g3_vals), replace=True).mean()
        deltas.append(g3_sample - g1_sample)
    deltas = np.array(deltas)
    return {
        "mean_delta_g3_minus_g1": float(deltas.mean()),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "excludes_zero": bool(np.percentile(deltas, 2.5) > 0 or np.percentile(deltas, 97.5) < 0),
    }


def main() -> None:
    g1 = per_seed_auroc_and_pooled_bootstrap(g1_test_scores, "G1_ukb_only_no_code_pretrain")
    g3 = per_seed_auroc_and_pooled_bootstrap(g3_test_scores, "G3_code_pretrain_ukb_finetune")
    diff = paired_style_diff_test(g1, g3)
    result = {
        "cohort_caveat": (
            "Rebuilt single-image-per-eid feature cache, 1,070/1,137 (94%) of the original "
            "stratified IHD-death-5y cohort (test n=161/171, 13/14 events retained). Not a "
            "byte-identical reproduction of the original single-run G1=0.508/G3=0.757 numbers -- "
            "same architecture and hyperparameters, near-identical cohort, now with seed variance."
        ),
        "G1": g1,
        "G3": g3,
        "G3_minus_G1_seed_mean_bootstrap": diff,
    }
    out = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/risk_stratification/t3_g1_g3_multiseed.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
