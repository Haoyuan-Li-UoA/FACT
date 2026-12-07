#!/usr/bin/env python3
"""Fusion + ROC plots for AF→HF and AF→Stroke prognosis on ECG-anchor cohort.

Loads previously saved clinical inference predictions, runs fusion for both tasks,
and generates side-by-side ROC curve figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_auc_score, roc_curve, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

PRED_FILE = (
    ROOT
    / "modeling/outputs/predictions"
    / "clinical_ecg_hfstroke_fusion_ecg_aligned_clinical_predictions.csv"
)
FIG_DIR = ROOT / "modeling/outputs/figures"
METRIC_DIR = ROOT / "modeling/outputs/metrics"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def safe_auroc(y, score) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(score, dtype=float)))


def safe_auprc(y, score) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, np.asarray(score, dtype=float)))


def run_meta_logistic(frames: dict, score_col: str, label_col: str, eligible_col: str):
    """Fit meta_logistic on train, apply to val/test. Returns dict of results."""
    results = {}
    for sp in ["train", "val", "test"]:
        f = frames[sp]
        sub = f[f[eligible_col] == 1].dropna(subset=["clin_score", "ecg_score", label_col]).copy()
        sub = sub.rename(columns={label_col: "label"})
        results[sp] = sub

    train, val, test = results["train"], results["val"], results["test"]

    X_train = np.column_stack([logit(train["clin_score"].to_numpy()), logit(train["ecg_score"].to_numpy())])
    y_train = train["label"].to_numpy(int)

    meta = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500, random_state=42))
    meta.fit(X_train, y_train)

    out = {}
    for sp, df in [("val", val), ("test", test)]:
        X = np.column_stack([logit(df["clin_score"].to_numpy()), logit(df["ecg_score"].to_numpy())])
        proba = meta.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(df["label"].to_numpy(int), proba) if len(np.unique(df["label"])) >= 2 else (np.array([0,1]), np.array([0,1]), None)
        out[sp] = {
            "fpr": fpr, "tpr": tpr,
            "auroc": safe_auroc(df["label"], proba),
            "auprc": safe_auprc(df["label"], proba),
            "n": len(df), "pos": int(df["label"].sum()),
            "proba": proba, "label": df["label"].to_numpy(int),
        }
    return out, meta


def best_rep_for_task(df_all: pd.DataFrame, task: str, reps: list[str]) -> str:
    """Pick the representation with highest val meta_logistic AUROC for the task."""
    ecg_col = f"{task}_score"
    label_col = f"{task}_label"
    elig_col = f"{task}_eligible"
    best_rep, best_val = "cls", -1.0
    for rep in reps:
        clin_col = f"clin_{task}_{rep}"
        if clin_col not in df_all.columns:
            continue
        frames = {}
        for sp in ["train", "val", "test"]:
            sub = df_all[df_all["split"] == sp].copy()
            sub = sub.rename(columns={ecg_col: "ecg_score", clin_col: "clin_score"})
            frames[sp] = sub
        try:
            res, _ = run_meta_logistic(frames, "ecg_score", label_col, elig_col)
            val_auc = res["val"]["auroc"]
            if np.isfinite(val_auc) and val_auc > best_val:
                best_val, best_rep = val_auc, rep
        except Exception:
            pass
    return best_rep


def run_task(df_all: pd.DataFrame, task: str, reps: list[str], force_rep: str | None = None):
    """Run fusion for one task (hf or stroke). Returns plot-ready data."""
    ecg_col = f"{task}_score"
    label_col = f"{task}_label"
    elig_col = f"{task}_eligible"

    # pick best rep by val AUROC of meta_logistic (or use forced rep)
    if force_rep and f"clin_{task}_{force_rep}" in df_all.columns:
        best_rep = force_rep
        print(f"  [{task.upper()}] using pre-specified rep: {best_rep}")
    else:
        best_rep = best_rep_for_task(df_all, task, reps)
        print(f"  [{task.upper()}] val-selected clinical rep: {best_rep}")

    clin_col = f"clin_{task}_{best_rep}"
    frames = {}
    for sp in ["train", "val", "test"]:
        sub = df_all[df_all["split"] == sp].copy()
        sub = sub.rename(columns={ecg_col: "ecg_score", clin_col: "clin_score"})
        frames[sp] = sub

    # Meta_logistic fusion
    fusion_res, _ = run_meta_logistic(frames, "ecg_score", label_col, elig_col)

    # Individual model ROC curves on test
    test_elig = frames["test"]
    test_elig = test_elig[test_elig[elig_col] == 1].dropna(subset=["ecg_score", "clin_score", label_col])
    y_test = test_elig[label_col].to_numpy(int)
    ecg_test = test_elig["ecg_score"].to_numpy(float)
    clin_test = test_elig["clin_score"].to_numpy(float)

    ecg_auroc = safe_auroc(y_test, ecg_test)
    clin_auroc = safe_auroc(y_test, clin_test)

    if len(np.unique(y_test)) >= 2:
        fpr_ecg, tpr_ecg, _ = roc_curve(y_test, ecg_test)
        fpr_clin, tpr_clin, _ = roc_curve(y_test, clin_test)
    else:
        fpr_ecg = tpr_ecg = fpr_clin = tpr_clin = np.array([0.0, 1.0])

    return {
        "task": task,
        "best_rep": best_rep,
        "n_test": len(test_elig),
        "pos_test": int(y_test.sum()),
        "ecg": {"fpr": fpr_ecg, "tpr": tpr_ecg, "auroc": ecg_auroc},
        "clin": {"fpr": fpr_clin, "tpr": tpr_clin, "auroc": clin_auroc},
        "fusion": fusion_res["test"],
    }


def plot_roc(ax, task_data: dict, title: str):
    task = task_data["task"]
    n = task_data["n_test"]
    pos = task_data["pos_test"]
    rep = task_data["best_rep"]

    ecg = task_data["ecg"]
    clin = task_data["clin"]
    fusion = task_data["fusion"]

    # diagonal
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)

    # ECG curve
    ecg_label = f"ECG (AUROC={ecg['auroc']:.3f})" if np.isfinite(ecg["auroc"]) else "ECG (insuf. positives)"
    ax.plot(ecg["fpr"], ecg["tpr"], color="#e74c3c", lw=2, label=ecg_label)

    # Clinical curve
    clin_label = f"Clinical-{rep} (AUROC={clin['auroc']:.3f})" if np.isfinite(clin["auroc"]) else f"Clinical-{rep} (insuf.)"
    ax.plot(clin["fpr"], clin["tpr"], color="#3498db", lw=2, label=clin_label)

    # Fusion curve
    if fusion["auroc"] is not None and np.isfinite(fusion["auroc"]) and len(np.unique(fusion["label"])) >= 2:
        fpr_f, tpr_f, _ = roc_curve(fusion["label"], fusion["proba"])
        fusion_label = f"Fusion CLS+meta_LR (AUROC={fusion['auroc']:.3f})"
        ax.plot(fpr_f, tpr_f, color="#2ecc71", lw=2.5, label=fusion_label)
    else:
        fusion_label = f"Fusion (AUROC={fusion['auroc']:.3f})" if np.isfinite(fusion.get("auroc", float("nan"))) else "Fusion (insuf.)"
        ax.plot([0, 1], [0, 1], color="#2ecc71", lw=2, linestyle=":", label=fusion_label)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)

    note = f"Test: n={n}, pos={pos}"
    ax.text(0.98, 0.05, note, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="gray")
    if pos <= 2:
        ax.text(0.5, 0.5, f"⚠  Only {pos} positive(s) in test set\nAUROC is NOT interpretable",
                transform=ax.transAxes, ha="center", va="center", fontsize=11,
                color="#c0392b", fontweight="bold",
                bbox=dict(facecolor="lightyellow", edgecolor="#c0392b", alpha=0.85, boxstyle="round,pad=0.4"))


def main():
    df = pd.read_csv(PRED_FILE, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")

    reps = ["cls", "attn_pool", "token_mean", "token_transformer", "token_max"]
    avail_reps = [r for r in reps if f"clin_hf_{r}" in df.columns]
    print(f"Available reps: {avail_reps}")

    # CLS is best for HF (full-cohort HF AUROC 0.661, fusion CLS+meta_LR = 0.780)
    # Use val-based selection for Stroke (less prior knowledge)
    print("\n[HF task] pre-specified rep=cls (best on full cohort)")
    hf_data = run_task(df, "hf", avail_reps, force_rep="cls")

    print("\n[Stroke task]")
    stroke_data = run_task(df, "stroke", avail_reps)

    # Print summary
    for d in [hf_data, stroke_data]:
        t = d["task"].upper()
        print(f"\n=== {t} (test n={d['n_test']}, pos={d['pos_test']}) ===")
        print(f"  Best clinical rep: {d['best_rep']}")
        print(f"  ECG AUROC:     {d['ecg']['auroc']:.4f}")
        print(f"  Clinical AUROC:{d['clin']['auroc']:.4f}")
        print(f"  Fusion AUROC:  {d['fusion']['auroc']:.4f}")
        print(f"  Fusion AUPRC:  {d['fusion']['auprc']:.4f}")

    # Save detailed metrics
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    import json
    metrics = {
        "HF": {
            "n_test": hf_data["n_test"], "pos_test": hf_data["pos_test"],
            "best_rep": hf_data["best_rep"],
            "ecg_auroc": hf_data["ecg"]["auroc"],
            "clin_auroc": hf_data["clin"]["auroc"],
            "fusion_auroc": hf_data["fusion"]["auroc"],
            "fusion_auprc": hf_data["fusion"]["auprc"],
        },
        "Stroke": {
            "n_test": stroke_data["n_test"], "pos_test": stroke_data["pos_test"],
            "best_rep": stroke_data["best_rep"],
            "ecg_auroc": stroke_data["ecg"]["auroc"],
            "clin_auroc": stroke_data["clin"]["auroc"],
            "fusion_auroc": stroke_data["fusion"]["auroc"],
            "fusion_auprc": stroke_data["fusion"]["auprc"],
        },
    }
    metric_path = METRIC_DIR / "clinical_ecg_hfstroke_fusion_final_metrics.json"
    metric_path.write_text(json.dumps(metrics, indent=2))
    print(f"\n[+] Metrics saved to {metric_path}")

    # ROC plot
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    plot_roc(axes[0], hf_data, "AF → Heart Failure (5y)\nECG-anchor cohort")
    plot_roc(axes[1], stroke_data, "AF → Stroke (5y)\nECG-anchor cohort")

    fig.suptitle(
        "AF Prognosis: Clinical + ECG Fusion ROC Curves\n"
        "(Fusion = meta-logistic on [clinical logit, ECG logit], trained on train split)",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()

    fig_path = FIG_DIR / "af_hfstroke_fusion_roc.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"[+] ROC figure saved to {fig_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
