#!/usr/bin/env python3
"""Approach 1: 22-feature-matched logistic regression trained on UKB, applied to community.

22 features = community features that are also non-missing in UKB manifest
(excludes: heart_rate 100% missing, diabetes/hypertension not in UKB 136-feat set)

Outputs:
  community_data_clean/validation_results/approach1_lr_predictions.csv
  community_data_clean/validation_results/approach1_lr_metrics.json
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.impute import SimpleImputer

ROOT        = Path(__file__).resolve().parents[1]
FULL_UKB    = ROOT / "ukb_clincial_data_clean/ukb_full_disease_cohort.csv"
ECG_SPLIT   = ROOT / "ecg-image-modeling/outputs/manifests/master_eid_split.csv"
ECG_MANIFEST= ROOT / "ecg-image-modeling/outputs/manifests/clinical_ecg_matched_manifest.csv"
COMM_CLN    = ROOT / "community_data_clean/clinical_features.csv"
COMM_MAN    = ROOT / "community_data_clean/cohort_manifest.csv"
OUT_DIR     = ROOT / "community_data_clean/validation_results"

# 22 features available in both UKB manifest (non-missing) and community data
FEATURES_22 = [
    "sex", "age", "bmi",
    "sbp", "dbp",
    "hb", "leukocyte", "plateletcount",
    "hdl", "ldl", "totalcholesterol", "triglycerides",
    "albumin", "creatinine", "alanine_aminotransferase", "ast",
    "totalbilirubin", "conjugatedbilirubin", "glu",
    "bloodurea",
    "drinking", "smoking",
]


def sens_at_spec(y_true, y_score, target_spec=0.90):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    spec = 1 - fpr
    idx = np.searchsorted(spec[::-1], target_spec, side="left")
    return float(tpr[::-1][min(idx, len(tpr) - 1)])


def compute_metrics(y_true, y_score, label):
    pos = int(y_true.sum())
    neg = int(len(y_true) - pos)
    if pos == 0 or neg == 0:
        return {"n": len(y_true), "n_pos": pos, "auroc": float("nan")}
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))
    s90   = sens_at_spec(y_true, y_score)
    print(f"  {label:35s}  N={len(y_true):5d}  pos={pos:4d}  AUROC={auroc:.4f}  AUPRC={auprc:.4f}  Sens@Sp90={s90:.4f}")
    return {"n": len(y_true), "n_pos": pos, "auroc": auroc, "auprc": auprc, "sens_at_spec90": s90}


def main():
    # ── Full UKB clinical data ─────────────────────────────────────────────────
    print("Loading full UKB clinical cohort …")
    ukb_full = pd.read_csv(FULL_UKB, low_memory=False)
    # Prevalent IHD: IHD==0 (never) OR IHD==1 AND years_to_IHD<=0 (pre-existing)
    prevalent_mask = (ukb_full["IHD"] == 0) | (
        (ukb_full["IHD"] == 1) & (ukb_full["years_to_IHD"].fillna(1) <= 0)
    )
    ukb_full = ukb_full[prevalent_mask].copy()
    ukb_full["ihd_prev"] = (
        (ukb_full["IHD"] == 1) & (ukb_full["years_to_IHD"].fillna(1) <= 0)
    ).astype(int)
    print(f"  Full UKB prevalent cohort: {len(ukb_full):,}  IHD+: {ukb_full['ihd_prev'].sum():,}")

    # Exclude ECG test-set subjects to avoid leakage
    ecg_split = pd.read_csv(ECG_SPLIT)
    test_eids = set(ecg_split[ecg_split["split"] == "test"]["eid"])
    ecg_test_rows = ukb_full[ukb_full["eid"].isin(test_eids)].copy()
    trainval  = ukb_full[~ukb_full["eid"].isin(test_eids)].copy()
    print(f"  Train+val: {len(trainval):,}  ECG test reserved: {len(ecg_test_rows):,}")

    # Stratified 80/20 train/val split
    from sklearn.model_selection import train_test_split as tts
    train_df, val_df = tts(
        trainval, test_size=0.20, random_state=42,
        stratify=trainval["ihd_prev"].clip(0, 1),
    )
    # ECG-matched test set (for UKB internal evaluation)
    ecg_manifest = pd.read_csv(ECG_MANIFEST, low_memory=False)
    ecg_test = ecg_manifest[ecg_manifest["split"] == "test"].copy()
    ecg_test["ihd_prev"] = ecg_test["IHD"].astype(int)

    print(f"  Train={len(train_df):,} (pos={train_df['ihd_prev'].sum():,})")
    print(f"  Val  ={len(val_df):,} (pos={val_df['ihd_prev'].sum():,})")
    print(f"  ECG test={len(ecg_test):,} (pos={ecg_test['ihd_prev'].sum():,})")

    def to_float(sub_df, label_col="ihd_prev"):
        X = sub_df[FEATURES_22].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
        y = sub_df[label_col].values.astype(int)
        return X, y

    X_train, y_train = to_float(train_df)
    X_val,   y_val   = to_float(val_df)
    X_test,  y_test  = to_float(ecg_test, label_col="ihd_prev")

    print(f"\nFeature missing rates (train, imputed with median):")
    for j, f in enumerate(FEATURES_22):
        pct = np.isnan(X_train[:, j]).mean()
        if pct > 0.01:
            print(f"  {f}: {pct:.1%}")

    # ── Grid-search C on val ──────────────────────────────────────────────────
    print("\nGrid-searching C on val set …")
    pipe_fn = lambda C: Pipeline([
        ("imp",   SimpleImputer(strategy="median")),
        ("scl",   StandardScaler()),
        ("clf",   LogisticRegression(C=C, class_weight="balanced",
                                      max_iter=1000, solver="lbfgs")),
    ])
    best_C, best_auc = None, -1
    for C in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
        pipe = pipe_fn(C)
        pipe.fit(X_train, y_train)
        auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
        print(f"  C={C:.3f}  val AUROC={auc:.4f}")
        if auc > best_auc:
            best_auc, best_C = auc, C
    print(f"  → best C={best_C}  val AUROC={best_auc:.4f}")

    # ── Final model: train + val ──────────────────────────────────────────────
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    final_pipe = pipe_fn(best_C)
    final_pipe.fit(X_trainval, y_trainval)

    # ── UKB test evaluation ───────────────────────────────────────────────────
    print("\n── UKB internal test ──")
    ukb_score = final_pipe.predict_proba(X_test)[:, 1]
    ukb_metrics = compute_metrics(y_test, ukb_score, "approach1_lr (UKB test)")

    # ── Community evaluation ──────────────────────────────────────────────────
    print("\n── Community external ──")
    comm_cln = pd.read_csv(COMM_CLN).drop_duplicates("ecg_id")
    comm_man = pd.read_csv(COMM_MAN)
    df = comm_man[["ecg_id", "ihd_label", "community", "task"]].merge(
        comm_cln, on="ecg_id", how="left")

    X_comm = df[FEATURES_22].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    y_comm = df["ihd_label"].values.astype(int)
    scores = final_pipe.predict_proba(X_comm)[:, 1]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_df = df[["ecg_id", "ihd_label", "community", "task"]].copy()
    pred_df["approach1_lr_score"] = scores
    pred_df.to_csv(OUT_DIR / "approach1_lr_predictions.csv", index=False)

    metrics = {"ukb_internal_test": ukb_metrics,
               "community_screening_overall": {}, "per_community": {},
               "shangjin_hospital_reference": {}}

    # Community screening (XHG+XJH) only
    prev_mask = df["task"].values == "prevalent"
    overall = compute_metrics(y_comm[prev_mask], scores[prev_mask], "approach1_lr (XHG+XJH)")
    metrics["community_screening_overall"] = overall

    for comm, task in [("xihanggang","prevalent"), ("xiaojiahe","prevalent"), ("shangjin","hospital_ihd_vs_other")]:
        mask = (df["community"].values == comm) & (df["task"].values == task)
        if mask.sum() == 0: continue
        label = f"approach1_lr ({comm})"
        m = compute_metrics(y_comm[mask], scores[mask], label)
        if task == "prevalent":
            metrics["per_community"][comm] = m
        else:
            metrics["shangjin_hospital_reference"][comm] = m

    (OUT_DIR / "approach1_lr_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved → {OUT_DIR}/approach1_lr_metrics.json")

    # ── Print comparison ──────────────────────────────────────────────────────
    print("\n── Summary: Approach 1 vs Baseline (community screening only) ──")
    baseline = {"xihanggang": 0.6218, "xiaojiahe": 0.6130, "overall": 0.5991}
    new_overall = metrics["community_screening_overall"]["auroc"]
    print(f"  {'XHG+XJH overall':20s}  Baseline={baseline['overall']:.4f}  Approach1={new_overall:.4f}  Δ={new_overall-baseline['overall']:+.4f}")
    for comm in ["xihanggang", "xiaojiahe"]:
        if comm in metrics["per_community"]:
            new = metrics["per_community"][comm]["auroc"]
            base = baseline.get(comm, float("nan"))
            print(f"  {comm:20s}  Baseline={base:.4f}  Approach1={new:.4f}  Δ={new-base:+.4f}")
    print("\n  [SJ hospital reference - different task]")
    for comm, m in metrics["shangjin_hospital_reference"].items():
        print(f"  {comm:20s}  Approach1={m['auroc']:.4f}")


if __name__ == "__main__":
    main()
