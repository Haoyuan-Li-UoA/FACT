#!/usr/bin/env python3
"""Cascade / uncertainty-weighted ensemble analysis.

Strategy: use feat_mlp confidence to route samples.
  - Confident samples (feat prob near 0 or 1): trust features alone
  - Uncertain samples (feat prob near 0.5): let deep model dominate

Uncertainty-weighted blend:
  u = 4 * p_feat * (1 - p_feat)          # 0 when certain, 1 when p=0.5
  p_blend = (1 - u) * p_feat + u * p_deep

Also sweeps alpha: p_blend = (1-alpha)*p_feat + alpha*p_deep to find optimal mix.

Outputs:
  - Console table: AUROC for feat_mlp, deep, uncertainty-blend, optimal-alpha-blend
  - cascade_analysis_{task}.json
  - cascade_uncertainty_distribution_{task}.png
  - cascade_subgroup_auroc_{task}.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR  = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
METRIC_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"

TASK_META = {
    "af_prevalent":  {"label_col": "y_AF_prevalent",  "mask_col": "mask_AF_prevalent"},
    "ihd_prevalent": {"label_col": "y_IHD_prevalent", "mask_col": "mask_IHD_prevalent"},
}

# Candidate deep models to blend with feat_mlp (in order of preference)
DEEP_CANDIDATES = {
    "af_prevalent": [
        ("sigaware",    "leadtok_af_sigaware_clean_d256_e8_predictions.csv",    "pred_AF_prevalent"),
        ("global_feat", "diag_global_feat_af_prevalent_predictions.csv",         "pred_AF_prevalent"),
        ("cls_feat",    "diag_cls_feat_af_prevalent_predictions.csv",            "pred_AF_prevalent"),
        ("full_fusion", "diag_full_fusion_af_prevalent_predictions.csv",         "pred_AF_prevalent"),
    ],
    "ihd_prevalent": [
        ("sigaware",    "leadtok_ihd_sigaware_clean_d256_e8_predictions.csv",   "pred_IHD_prevalent"),
        ("global_feat", "diag_global_feat_ihd_prevalent_predictions.csv",        "pred_IHD_prevalent"),
        ("cls_feat",    "diag_cls_feat_ihd_prevalent_predictions.csv",           "pred_IHD_prevalent"),
        ("full_fusion", "diag_full_fusion_ihd_prevalent_predictions.csv",        "pred_IHD_prevalent"),
    ],
}


def safe_auc(y, p, kind="roc"):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or len(y) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def load_test(fname, pred_col, label_col, mask_col):
    path = PRED_DIR / fname
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["split"] == "test"]
    mask = df[mask_col].to_numpy(float) > 0.5
    y    = df[label_col].to_numpy(float)[mask]
    p    = df[pred_col].to_numpy(float)[mask]
    eid  = df["eid"].to_numpy(int)[mask]
    return y, p, eid


def sweep_alpha(y, p_feat, p_deep, steps=101):
    alphas = np.linspace(0, 1, steps)
    aurocs = [safe_auc(y, (1 - a) * p_feat + a * p_deep) for a in alphas]
    best_i = int(np.nanargmax(aurocs))
    return alphas[best_i], aurocs[best_i], alphas, aurocs


def uncertainty_blend(p_feat, p_deep):
    u = 4.0 * p_feat * (1.0 - p_feat)
    return (1.0 - u) * p_feat + u * p_deep, u


def subgroup_auroc(y, p, uncertainty, thresholds=(0.2, 0.5, 0.8)):
    results = {}
    # Easy: low uncertainty (confident feature model)
    easy = uncertainty <= thresholds[0]
    hard = uncertainty >= thresholds[1]
    mid  = ~easy & ~hard
    for label, mask in [("easy (u≤0.2)", easy), ("mid (0.2<u<0.5)", mid), ("hard (u≥0.5)", hard)]:
        yy, pp = y[mask], p[mask]
        results[label] = {
            "n": int(mask.sum()),
            "pos": int(yy.sum()),
            "auroc": safe_auc(yy, pp),
        }
    return results


def run_analysis(task: str) -> dict:
    meta   = TASK_META[task]
    feat_data = load_test(
        f"diag_feat_mlp_{task}_predictions.csv",
        f"pred_{meta['label_col'].replace('y_', '')}",
        meta["label_col"], meta["mask_col"],
    )
    if feat_data is None:
        print(f"[{task}] feat_mlp predictions not found — run with --eval-only first")
        return {}
    y_feat, p_feat, eid_feat = feat_data
    auroc_feat = safe_auc(y_feat, p_feat)
    auprc_feat = safe_auc(y_feat, p_feat, "pr")
    print(f"\n{'='*60}")
    print(f"Task: {task}")
    print(f"  feat_mlp alone:  AUROC={auroc_feat:.4f}  AUPRC={auprc_feat:.4f}  n={len(y_feat)}  pos={int(y_feat.sum())}")

    results = {
        "task": task,
        "feat_mlp": {"auroc": auroc_feat, "auprc": auprc_feat},
        "blends": {},
    }

    fig_dist, ax_dist = plt.subplots(figsize=(8, 4))
    ax_dist.hist(p_feat[y_feat == 0], bins=50, alpha=0.5, label="neg", color="steelblue", density=True)
    ax_dist.hist(p_feat[y_feat == 1], bins=50, alpha=0.5, label="pos", color="tomato",   density=True)
    ax_dist.set_xlabel("feat_mlp probability"); ax_dist.set_ylabel("density")
    ax_dist.set_title(f"{task}: feat_mlp predicted probability distribution")
    ax_dist.legend(); fig_dist.tight_layout()
    dist_path = PRED_DIR.parent / "models" / f"cascade_uncertainty_distribution_{task}.png"
    fig_dist.savefig(dist_path, dpi=120); plt.close(fig_dist)
    print(f"  Distribution plot: {dist_path}")

    fig_sub, ax_sub = plt.subplots(figsize=(10, 5))
    bar_labels, bar_feat, bar_blend = [], [], []

    for deep_name, deep_file, deep_pred_col in DEEP_CANDIDATES[task]:
        deep_data = load_test(deep_file, deep_pred_col, meta["label_col"], meta["mask_col"])
        if deep_data is None:
            print(f"  [{deep_name}] predictions not found, skipping")
            continue
        y_deep, p_deep, eid_deep = deep_data

        # Align on eid
        idx_feat = {e: i for i, e in enumerate(eid_feat)}
        common = [e for e in eid_deep if e in idx_feat]
        if len(common) < len(y_feat) * 0.8:
            print(f"  [{deep_name}] poor eid overlap ({len(common)}/{len(y_feat)}), skipping")
            continue
        fi = np.array([idx_feat[e] for e in common])
        di = np.array([i for i, e in enumerate(eid_deep) if e in idx_feat])
        yc, pf, pd_ = y_feat[fi], p_feat[fi], p_deep[di]

        auroc_deep = safe_auc(yc, pd_)
        auprc_deep = safe_auc(yc, pd_, "pr")

        # Uncertainty-weighted blend
        p_ublend, uncertainty = uncertainty_blend(pf, pd_)
        auroc_ublend = safe_auc(yc, p_ublend)
        auprc_ublend = safe_auc(yc, p_ublend, "pr")

        # Optimal alpha sweep
        best_alpha, auroc_alpha, alphas, aurocs_alpha = sweep_alpha(yc, pf, pd_)
        auprc_alpha = safe_auc(yc, (1 - best_alpha) * pf + best_alpha * pd_, "pr")

        print(f"\n  -- blend with {deep_name} --")
        print(f"     deep alone:          AUROC={auroc_deep:.4f}  AUPRC={auprc_deep:.4f}")
        print(f"     uncertainty blend:   AUROC={auroc_ublend:.4f}  AUPRC={auprc_ublend:.4f}")
        print(f"     optimal alpha={best_alpha:.2f}: AUROC={auroc_alpha:.4f}  AUPRC={auprc_alpha:.4f}")

        # Subgroup breakdown (uncertainty-blend)
        sg = subgroup_auroc(yc, p_ublend, uncertainty)
        print(f"     subgroup breakdown (uncertainty-blend):")
        for grp, s in sg.items():
            print(f"       {grp:25s}: n={s['n']:5d}  pos={s['pos']:4d}  AUROC={s['auroc']:.4f}")

        results["blends"][deep_name] = {
            "deep_auroc": auroc_deep, "deep_auprc": auprc_deep,
            "uncertainty_blend_auroc": auroc_ublend, "uncertainty_blend_auprc": auprc_ublend,
            "optimal_alpha": best_alpha,
            "optimal_blend_auroc": auroc_alpha, "optimal_blend_auprc": auprc_alpha,
            "subgroups": sg,
        }

        bar_labels.append(deep_name)
        bar_feat.append(safe_auc(yc, pf))
        bar_blend.append(auroc_ublend)

    # Subgroup bar chart
    if bar_labels:
        x = np.arange(len(bar_labels))
        w = 0.35
        ax_sub.bar(x - w/2, bar_feat,  w, label="feat_mlp", color="steelblue", alpha=0.8)
        ax_sub.bar(x + w/2, bar_blend, w, label="uncertainty blend", color="darkorange", alpha=0.8)
        ax_sub.set_xticks(x); ax_sub.set_xticklabels(bar_labels)
        ax_sub.set_ylabel("Test AUROC"); ax_sub.set_title(f"{task}: feat_mlp vs uncertainty blend")
        ax_sub.legend(); ax_sub.set_ylim(0.65, 0.85); fig_sub.tight_layout()
        sub_path = PRED_DIR.parent / "models" / f"cascade_subgroup_auroc_{task}.png"
        fig_sub.savefig(sub_path, dpi=120); plt.close(fig_sub)
        print(f"\n  Subgroup bar chart: {sub_path}")

    out_path = METRIC_DIR / f"cascade_analysis_{task}.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["af_prevalent", "ihd_prevalent", "all"], default="all")
    args = p.parse_args()
    tasks = ["af_prevalent", "ihd_prevalent"] if args.task == "all" else [args.task]
    for t in tasks:
        run_analysis(t)


if __name__ == "__main__":
    main()
