"""
Logistic Regression baseline: UKB handcrafted ECG features → IHD 5y death prognosis
Uses pre-defined stratified split from ihd_prognosis_stratified_split.csv
train/val/test: ~795/171/171, ~64/14/14 positives.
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
FEAT_CSV   = ROOT / "ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv"
SPLIT_CSV  = ROOT / "ukb_all/ihd_prognosis_stratified_split.csv"
OUT_DIR    = ROOT / "ecg-signal-modeling/outputs/handcrafted_lr"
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
    print("Loading features …", flush=True)
    feats = pd.read_csv(FEAT_CSV, low_memory=False)
    feats = feats[feats["instance"] == 2].drop(columns=["instance"])

    split = pd.read_csv(SPLIT_CSV)
    df = feats.merge(split, on="eid", how="inner")
    print(f"Merged: {len(df)} subjects total", flush=True)

    feat_cols = [c for c in df.columns if c not in ("eid", "IHD_ecg_prog_death_5y", "ihd_prognosis_split")]

    tr = df[df["ihd_prognosis_split"] == "train"]
    va = df[df["ihd_prognosis_split"] == "val"]
    te = df[df["ihd_prognosis_split"] == "test"]

    X_tr, y_tr = tr[feat_cols].values.astype(np.float32), tr["IHD_ecg_prog_death_5y"].values.astype(int)
    X_va, y_va = va[feat_cols].values.astype(np.float32), va["IHD_ecg_prog_death_5y"].values.astype(int)
    X_te, y_te = te[feat_cols].values.astype(np.float32), te["IHD_ecg_prog_death_5y"].values.astype(int)
    print(f"  train {len(y_tr)} ({y_tr.sum()} pos) | val {len(y_va)} ({y_va.sum()} pos) | test {len(y_te)} ({y_te.sum()} pos)", flush=True)

    best_C, best_val = None, -1
    for C in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("lr",      LogisticRegression(C=C, max_iter=2000, solver="saga",
                                           class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        auc = roc_auc_score(y_va, pipe.predict_proba(X_va)[:, 1])
        print(f"  C={C:.4f}  val_AUROC={auc:.4f}", flush=True)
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
        "task": "ukb_ihd_death_5y_prognosis",
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "pos_train": int(y_tr.sum()), "pos_val": int(y_va.sum()), "pos_test": int(y_te.sum()),
        "best_C": best_C,
        "test_AUROC": round(auroc, 4), "test_AUROC_CI": [round(x,4) for x in auroc_ci],
        "test_AUPRC": round(auprc, 4), "test_AUPRC_CI": [round(x,4) for x in auprc_ci],
        "test_Brier": round(brier, 4),
    }
    print(json.dumps(metrics, indent=2), flush=True)

    out_json = OUT_DIR / "ukb_ihd_death_prognosis_metrics.json"
    out_csv  = OUT_DIR / "ukb_ihd_death_prognosis_predictions.csv"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame({"eid": te["eid"].values, "y_true": y_te, "y_prob": y_prob}).to_csv(out_csv, index=False)
    print(f"Saved → {out_json}", flush=True)


if __name__ == "__main__":
    main()
