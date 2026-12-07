#!/usr/bin/env python3
"""Collect significance-aware experiment results into a formatted ablation table.

Reads metric JSON files from ecg-signal-modeling/outputs/metrics/ and prints
a LaTeX + markdown summary table for the thesis.

Usage:
  python build_ablation_table.py [--task af_prevalent|ihd_prevalent|all]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"

# Each entry: (display_name, metric_file, task_key_auroc, task_key_auprc)
# task_key_* is the key inside the JSON for the test metric.
ROWS = {
    "af_prevalent": [
        ("ECGFounder global MLP (baseline)",
         "ecgfounder_12lead_af_prevalent_global_single_metrics.json",
         "test_AF_prevalent_auroc", "test_AF_prevalent_auprc"),
        ("12-lead token Transformer, no aux",
         "leadtok_af_noaux_clean_d256_e8_metrics.json",
         "test_AF_prevalent_auroc", "test_AF_prevalent_auprc"),
        ("+ feature supervision only (alpha_terr=0)",
         "leadtok_af_featonly_d256_e8_metrics.json",
         "test_AF_prevalent_auroc", "test_AF_prevalent_auprc"),
        ("+ territory + feature supervision (full sigaware)",
         "leadtok_af_sigaware_clean_d256_e8_metrics.json",
         "test_AF_prevalent_auroc", "test_AF_prevalent_auprc"),
        ("HeartLang QRS-token MICCAI (frozen backbone)",
         "heartlang_miccai_af_prior_d256_l12_e8_metrics.json",
         "test_AF_prevalent_auroc", "test_AF_prevalent_auprc"),
    ],
    "ihd_prevalent": [
        ("ECGFounder global MLP (baseline)",
         "ecgfounder_12lead_ihdprevalent_global_single_metrics.json",
         "test_IHD_prevalent_auroc", "test_IHD_prevalent_auprc"),
        ("12-lead token Transformer, no aux",
         "leadtok_ihd_noaux_clean_d256_e8_metrics.json",
         "test_IHD_prevalent_auroc", "test_IHD_prevalent_auprc"),
        ("+ feature supervision only (alpha_terr=0)",
         "leadtok_ihd_featonly_d256_e8_metrics.json",
         "test_IHD_prevalent_auroc", "test_IHD_prevalent_auprc"),
        ("+ territory + feature supervision (full sigaware)",
         "leadtok_ihd_sigaware_clean_d256_e8_metrics.json",
         "test_IHD_prevalent_auroc", "test_IHD_prevalent_auprc"),
    ],
}


def load_metric(fname: str, auroc_key: str, auprc_key: str):
    path = METRICS_DIR / fname
    if not path.exists():
        return None, None
    with path.open() as f:
        d = json.load(f)
    auroc = d.get(auroc_key)
    auprc = d.get(auprc_key)
    return auroc, auprc


def fmt(v):
    if v is None:
        return "  —  "
    return f"{v:.4f}"


def print_table(task: str) -> None:
    rows = ROWS[task]
    print(f"\n## {task.replace('_', ' ').title()}\n")

    # Markdown
    print("| Model | Test AUROC | Test AUPRC |")
    print("|---|---:|---:|")
    best_auroc = -1.0
    for name, fname, ak, pk in rows:
        auroc, auprc = load_metric(fname, ak, pk)
        marker = " ←" if auroc is not None and auroc > best_auroc else ""
        if auroc is not None and auroc > best_auroc:
            best_auroc = auroc
        print(f"| {name} | {fmt(auroc)} | {fmt(auprc)} |{marker}")

    print()

    # LaTeX
    print("LaTeX snippet:\n")
    print(r"\begin{tabular}{lcc}")
    print(r"\toprule")
    print(r"Model & AUROC & AUPRC \\ \midrule")
    for name, fname, ak, pk in rows:
        auroc, auprc = load_metric(fname, ak, pk)
        print(f"{name} & {fmt(auroc)} & {fmt(auprc)} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["af_prevalent", "ihd_prevalent", "all"], default="all")
    args = p.parse_args()

    tasks = list(ROWS.keys()) if args.task == "all" else [args.task]
    for t in tasks:
        print_table(t)


if __name__ == "__main__":
    main()
