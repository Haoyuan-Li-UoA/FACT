#!/usr/bin/env python3
"""CODE-15% foundation embedding probes.

Two probe families are emitted:
  1. clinical ECG feature decoding: embedding -> handcrafted feature R²
  2. current ECG diagnosis labels: embedding -> CODE labels AUROC/AUPRC

Missing foundation embeddings are skipped so the same script can be rerun as
more CODE-15% embeddings are extracted.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgWarning
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=LinAlgWarning)

ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "features"
METRIC_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
PRED_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
HC_PATH = FEAT_DIR / "code15" / "handcrafted_curated.csv"
LABEL_PATH = ROOT / "external_data" / "code15_manifests" / "code15_task1_current_ecg_diagnosis_recovered_manifest.csv"

MODELS = [
    ("ECGFounder", "ecgfounder_12lead_code15.npz", "ecgfounder_12lead_code15_{tag}.npz", 1024),
    ("ST-MEM", "stmem_base_code15.npz", "stmem_base_code15_{tag}.npz", 768),
    ("ECG-JEPA", "ecgjepa_code15.npz", "ecgjepa_code15_{tag}.npz", 768),
]

PROBES = {
    "global_RR_s": ("平均RR间期", "节律"),
    "rhythm_heart_rate": ("心率", "节律"),
    "rhythm_RR_std_ms": ("HRV(RR标准差)", "节律"),
    "rhythm_af_irregularity": ("AF不规则性", "节律"),
    "global_QRS_s": ("QRS时程(估计)", "时程"),
    "global_PR_s": ("PR间期(估计)", "时程"),
    "global_QTc_Bazett": ("QTc(Bazett估计)", "时程"),
    "V2_ST80": ("V2 ST80", "形态-ST"),
    "II_ST80": ("II ST80", "形态-ST"),
    "aVR_STJ": ("aVR STJ", "形态-ST"),
    "V3_T_neg": ("V3 T波负向", "形态-T波"),
    "V4_T_neg": ("V4 T波负向", "形态-T波"),
    "II_T_neg": ("II T波负向", "形态-T波"),
    "II_Q_neg": ("II Q波", "形态-Q波"),
    "V3_Q_neg": ("V3 Q波", "形态-Q波"),
    "V5_R_pos": ("V5 R波幅度", "形态-R波"),
    "aVL_R_pos": ("aVL R波幅度", "形态-R波"),
}

LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF", "normal_ecg"]
RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0]
CLS_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n-feature-probe", type=int, default=5000, help="Per-split train sample cap for R² feature probes; 0 = all train.")
    p.add_argument("--out-tag", default="code15_foundation_benchmark")
    p.add_argument("--embedding-tag", default="", help="Use tagged embedding files, e.g. balanced_probe -> *_code15_balanced_probe.npz.")
    p.add_argument("--skip-feature-probe", action="store_true")
    p.add_argument("--skip-label-probe", action="store_true")
    return p.parse_args()


def read_embedding(path: Path) -> pd.DataFrame:
    cache = np.load(path)
    if "record_id" in cache:
        ids = cache["record_id"].astype(str)
    elif "eids" in cache:
        ids = cache["eids"].astype(str)
    else:
        raise ValueError(f"{path} has no record_id/eids")
    x = cache["features"].astype(np.float32)
    emb = pd.DataFrame({"record_id": ids, "_emb_idx": np.arange(len(ids), dtype=np.int64)})
    return emb, x


def safe_auc(y: np.ndarray, score: np.ndarray, kind: str) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score) if kind == "roc" else average_precision_score(y, score))


def feature_probe(model_name: str, fname: str, n_cap: int) -> dict:
    path = FEAT_DIR / fname
    if not path.exists():
        return {"model": model_name, "status": "missing", "file": fname}
    emb_df, x_all = read_embedding(path)
    cols = ["record_id", *PROBES.keys()]
    hc = pd.read_csv(HC_PATH, usecols=cols, low_memory=False)
    hc["record_id"] = hc["record_id"].astype(str)
    df = emb_df.merge(hc, on="record_id", how="inner")
    if n_cap > 0:
        df = df.head(n_cap).copy()
    x = x_all[df["_emb_idx"].to_numpy()]
    xz = StandardScaler().fit_transform(x)

    out = {"model": model_name, "status": "ok", "n": int(len(df)), "file": fname}
    for col in PROBES:
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
        m = np.isfinite(y)
        if m.sum() < 100 or np.nanstd(y[m]) <= 1e-8:
            out[col] = float("nan")
            continue
        yy = (y[m] - y[m].mean()) / (y[m].std() + 1e-8)
        best = -np.inf
        for alpha in RIDGE_ALPHAS:
            r2 = float(cross_val_score(Ridge(alpha=alpha), xz[m], yy, cv=5, scoring="r2").mean())
            best = max(best, r2)
        out[col] = float(np.clip(best, -0.05, 1.0))
    return out


def label_probe(model_name: str, fname: str) -> tuple[list[dict], pd.DataFrame]:
    path = FEAT_DIR / fname
    if not path.exists():
        return [{"model": model_name, "status": "missing", "file": fname}], pd.DataFrame()
    emb_df, x_all = read_embedding(path)
    labels = pd.read_csv(LABEL_PATH, usecols=["exam_id", "split", *LABELS])
    labels["record_id"] = labels["exam_id"].astype(str)
    for lab in LABELS:
        labels[lab] = labels[lab].astype(bool).astype(int)
    df = labels.merge(emb_df, on="record_id", how="inner")
    x = x_all[df["_emb_idx"].to_numpy()]
    split_arr = df["split"].to_numpy()
    rows, pred_rows = [], []
    for lab in LABELS:
        y = df[lab].to_numpy(np.int64)
        masks = {s: split_arr == s for s in ["train", "val", "test"]}
        best = None
        for alpha in CLS_ALPHAS:
            clf = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("ridge", RidgeClassifier(alpha=alpha, class_weight="balanced")),
                ]
            )
            clf.fit(x[masks["train"]], y[masks["train"]])
            val_score = clf.decision_function(x[masks["val"]])
            auroc = safe_auc(y[masks["val"]], val_score, "roc")
            auprc = safe_auc(y[masks["val"]], val_score, "pr")
            if best is None or auroc > best["val_auroc"]:
                best = {"alpha": float(alpha), "val_auroc": auroc, "val_auprc": auprc, "model": clf}
        clf = best["model"]
        row = {
            "model": model_name,
            "label": lab,
            "status": "ok",
            "file": fname,
            "best_alpha": best["alpha"],
        }
        for split, mask in masks.items():
            score = clf.decision_function(x[mask])
            yy = y[mask]
            row[f"{split}_n"] = int(mask.sum())
            row[f"{split}_pos"] = int(yy.sum())
            row[f"{split}_auroc"] = safe_auc(yy, score, "roc")
            row[f"{split}_auprc"] = safe_auc(yy, score, "pr")
            pred_rows.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "label": lab,
                        "record_id": df.loc[mask, "record_id"].to_numpy(),
                        "split": split,
                        "y": yy,
                        "score": score,
                    }
                )
            )
        rows.append(row)
    return rows, pd.concat(pred_rows, ignore_index=True)


def main() -> None:
    args = parse_args()
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    feature_rows = []
    label_rows = []
    label_preds = []

    models = []
    for name, default_fname, tagged_template, dim in MODELS:
        fname = tagged_template.format(tag=args.embedding_tag) if args.embedding_tag else default_fname
        models.append((name, fname, dim))

    if not args.skip_feature_probe:
        print("Feature probes", flush=True)
        for name, fname, _ in models:
            print(f"  {name}", flush=True)
            feature_rows.append(feature_probe(name, fname, args.n_feature_probe))

    if not args.skip_label_probe:
        print("Label probes", flush=True)
        for name, fname, _ in models:
            print(f"  {name}", flush=True)
            rows, preds = label_probe(name, fname)
            label_rows.extend(rows)
            if not preds.empty:
                label_preds.append(preds)

    outputs = {}
    if feature_rows:
        feature_json = METRIC_DIR / f"{args.out_tag}_feature_r2.json"
        feature_csv = METRIC_DIR / f"{args.out_tag}_feature_r2.csv"
        feature_json.write_text(json.dumps(feature_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(feature_rows).to_csv(feature_csv, index=False)
        outputs["feature_json"] = str(feature_json)
        outputs["feature_csv"] = str(feature_csv)

    if label_rows:
        label_json = METRIC_DIR / f"{args.out_tag}_label_probe.json"
        label_csv = METRIC_DIR / f"{args.out_tag}_label_probe.csv"
        label_json.write_text(json.dumps(label_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(label_rows).to_csv(label_csv, index=False)
        outputs["label_json"] = str(label_json)
        outputs["label_csv"] = str(label_csv)
        if label_preds:
            pred_csv = PRED_DIR / f"{args.out_tag}_label_predictions.csv"
            pd.concat(label_preds, ignore_index=True).to_csv(pred_csv, index=False)
            outputs["pred_csv"] = str(pred_csv)

    print(json.dumps(outputs, indent=2), flush=True)

    ok = pd.DataFrame([r for r in label_rows if r.get("status") == "ok"])
    if not ok.empty:
        print("\nLabel probe summary by test AUROC", flush=True)
        for lab, part in ok.sort_values(["label", "test_auroc"], ascending=[True, False]).groupby("label", sort=False):
            print(f"\n{lab}", flush=True)
            print(part[["model", "best_alpha", "test_auroc", "test_auprc", "test_pos", "test_n"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
