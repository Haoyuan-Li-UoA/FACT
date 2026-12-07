"""
Logistic Regression: Train on CODE-15% all-cause mortality → Test on UKB IHD 5y death.
Feature space is identical (385 features, same names). Tests cross-dataset generalization.
Records with death=NaN (unknown follow-up) are excluded from CODE-15% training.
"""
import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

warnings.filterwarnings("ignore")

ROOT = Path("__FACT_ROOT__")
C15_FEAT_CSV   = ROOT / "ecg-signal-modeling/outputs/features/code15/handcrafted_curated.csv"
C15_MANIFEST   = ROOT / "ecg-signal-modeling/outputs/signal_data/code15/manifest.csv"
UKB_FEAT_CSV   = ROOT / "ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv"
UKB_SPLIT_CSV  = ROOT / "ukb_all/ihd_prognosis_stratified_split.csv"
OUT_DIR        = ROOT / "ecg-signal-modeling/outputs/handcrafted_lr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_ci(y_true, y_prob, fn, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) == 2:
            scores.append(fn(y_true[idx], y_prob[idx]))
    return tuple(np.percentile(scores, [2.5, 97.5]))


def main():
    # ── CODE-15% training data ──────────────────────────────────────────────
    print("Loading CODE-15% manifest …", flush=True)
    manifest = pd.read_csv(C15_MANIFEST)[["record_id", "death"]].dropna(subset=["death"])
    manifest["death"] = manifest["death"].astype(int)
    print(f"  Records with known outcome: {len(manifest)} ({manifest['death'].sum()} deaths)", flush=True)

    print("Loading CODE-15% features (large file, may take ~30s) …", flush=True)
    c15_feats = pd.read_csv(C15_FEAT_CSV, low_memory=False)
    df_c15 = c15_feats.merge(manifest, on="record_id", how="inner")
    print(f"  After merge: {len(df_c15)} records", flush=True)

    feat_cols = [c for c in df_c15.columns if c not in ("record_id", "death")]

    X_train = df_c15[feat_cols].values.astype(np.float32)
    y_train = df_c15["death"].values
    del df_c15, c15_feats  # free ~2GB

    # ── UKB IHD test set ───────────────────────────────────────────────────
    print("Loading UKB IHD test set …", flush=True)
    ukb_feats = pd.read_csv(UKB_FEAT_CSV, low_memory=False)
    ukb_feats = ukb_feats[ukb_feats["instance"] == 2].drop(columns=["instance"])
    split = pd.read_csv(UKB_SPLIT_CSV)
    ukb = ukb_feats.merge(split, on="eid", how="inner")

    te = ukb[ukb["ihd_prognosis_split"] == "test"]
    X_te = te[feat_cols].values.astype(np.float32)
    y_te = te["IHD_ecg_prog_death_5y"].values.astype(int)
    print(f"  UKB test: {len(y_te)} subjects, {y_te.sum()} positives", flush=True)

    # Also use UKB val for threshold/C tuning
    va = ukb[ukb["ihd_prognosis_split"] == "val"]
    X_va = va[feat_cols].values.astype(np.float32)
    y_va = va["IHD_ecg_prog_death_5y"].values.astype(int)

    # ── Train and tune C ───────────────────────────────────────────────────
    print("Training LR models …", flush=True)
    best_C, best_val = None, -1
    for C in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("lr",      LogisticRegression(C=C, max_iter=1000, solver="saga",
                                           class_weight="balanced", random_state=42,
                                           n_jobs=-1)),
        ])
        pipe.fit(X_train, y_train)
        # Tune on UKB IHD val (target domain val set)
        auc = roc_auc_score(y_va, pipe.predict_proba(X_va)[:, 1])
        print(f"  C={C:.4f}  ukb_val_AUROC={auc:.4f}", flush=True)
        if auc > best_val:
            best_val, best_C = auc, C

    print(f"Best C={best_C}", flush=True)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("lr",      LogisticRegression(C=best_C, max_iter=1000, solver="saga",
                                       class_weight="balanced", random_state=42,
                                       n_jobs=-1)),
    ])
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_te)[:, 1]

    auroc = roc_auc_score(y_te, y_prob)
    auprc = average_precision_score(y_te, y_prob)
    brier = brier_score_loss(y_te, y_prob)
    auroc_ci = bootstrap_ci(y_te, y_prob, roc_auc_score)
    auprc_ci = bootstrap_ci(y_te, y_prob, average_precision_score)

    metrics = {
        "task": "code15_mortality_to_ukb_ihd_death_transfer",
        "n_train_code15": int(len(y_train)),
        "pos_train_code15": int(y_train.sum()),
        "n_test_ukb_ihd": int(len(y_te)),
        "pos_test_ukb_ihd": int(y_te.sum()),
        "best_C": best_C,
        "test_AUROC": round(auroc, 4), "test_AUROC_CI": [round(x,4) for x in auroc_ci],
        "test_AUPRC": round(auprc, 4), "test_AUPRC_CI": [round(x,4) for x in auprc_ci],
        "test_Brier": round(brier, 4),
        "note": "Trained on CODE-15% all-cause mortality; tested on UKB IHD 5y death (same features, different cohort/dataset)",
    }
    print(json.dumps(metrics, indent=2), flush=True)

    out_json = OUT_DIR / "code15_to_ukb_ihd_transfer_metrics.json"
    out_csv  = OUT_DIR / "code15_to_ukb_ihd_transfer_predictions.csv"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame({"eid": te["eid"].values, "y_true": y_te, "y_prob": y_prob}).to_csv(out_csv, index=False)
    print(f"Saved → {out_json}", flush=True)


if __name__ == "__main__":
    main()
