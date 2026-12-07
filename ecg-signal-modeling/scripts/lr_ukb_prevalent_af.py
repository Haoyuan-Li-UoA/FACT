"""
Logistic Regression baseline: UKB handcrafted ECG features → Prevalent AF
Stratified 70/15/15 split by eid. L2 LR, C tuned on val AUROC.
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
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path("__FACT_ROOT__")
FEAT_CSV  = ROOT / "ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv"
LABEL_CSV = ROOT / "ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv"
OUT_DIR   = ROOT / "ecg-signal-modeling/outputs/handcrafted_lr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_ci(y_true, y_prob, fn, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    scores = [fn(y_true[idx := rng.integers(0, len(y_true), len(y_true))], y_prob[idx])
              for _ in range(n) if len(np.unique(y_true[idx := rng.integers(0, len(y_true), len(y_true))])) == 2]
    return tuple(np.percentile(scores, [2.5, 97.5]))


def main():
    print("Loading features …", flush=True)
    feats = pd.read_csv(FEAT_CSV, low_memory=False)
    feats = feats[feats["instance"] == 2].drop(columns=["instance"])

    labels = pd.read_csv(LABEL_CSV, low_memory=False)[["eid", "AF"]]
    df = feats.merge(labels, on="eid", how="inner")
    print(f"Merged: {len(df)} subjects, positives: {df['AF'].sum()}", flush=True)

    feat_cols = [c for c in df.columns if c not in ("eid", "AF")]
    X = df[feat_cols].values.astype(np.float32)
    y = df["AF"].values.astype(int)

    # Stratified 70/15/15
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, tmp_idx = next(sss.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, test_rel = next(sss2.split(X[tmp_idx], y[tmp_idx]))
    val_idx  = tmp_idx[val_rel]
    test_idx = tmp_idx[test_rel]

    X_tr, y_tr = X[train_idx], y[train_idx]
    X_va, y_va = X[val_idx],   y[val_idx]
    X_te, y_te = X[test_idx],  y[test_idx]
    print(f"  train {len(y_tr)} ({y_tr.sum()} pos) | val {len(y_va)} ({y_va.sum()} pos) | test {len(y_te)} ({y_te.sum()} pos)", flush=True)

    # Tune C on val AUROC
    best_C, best_val = None, -1
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("lr",      LogisticRegression(C=C, max_iter=2000, solver="saga",
                                           class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        auc = roc_auc_score(y_va, pipe.predict_proba(X_va)[:, 1])
        print(f"  C={C:.3f}  val_AUROC={auc:.4f}", flush=True)
        if auc > best_val:
            best_val, best_C = auc, C

    print(f"Best C={best_C}", flush=True)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("lr",      LogisticRegression(C=best_C, max_iter=2000, solver="saga",
                                       class_weight="balanced", random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)
    y_prob = pipe.predict_proba(X_te)[:, 1]

    auroc = roc_auc_score(y_te, y_prob)
    auprc = average_precision_score(y_te, y_prob)
    brier = brier_score_loss(y_te, y_prob)
    auroc_ci = bootstrap_ci(y_te, y_prob, roc_auc_score)
    auprc_ci = bootstrap_ci(y_te, y_prob, average_precision_score)

    metrics = {
        "task": "ukb_prevalent_af",
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "pos_train": int(y_tr.sum()), "pos_val": int(y_va.sum()), "pos_test": int(y_te.sum()),
        "best_C": best_C,
        "test_AUROC": round(auroc, 4), "test_AUROC_CI": [round(x,4) for x in auroc_ci],
        "test_AUPRC": round(auprc, 4), "test_AUPRC_CI": [round(x,4) for x in auprc_ci],
        "test_Brier": round(brier, 4),
    }
    print(json.dumps(metrics, indent=2), flush=True)

    out_json = OUT_DIR / "ukb_prevalent_af_metrics.json"
    out_csv  = OUT_DIR / "ukb_prevalent_af_predictions.csv"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame({"eid": df["eid"].values[test_idx], "y_true": y_te, "y_prob": y_prob}).to_csv(out_csv, index=False)
    print(f"Saved → {out_json}", flush=True)


if __name__ == "__main__":
    main()
