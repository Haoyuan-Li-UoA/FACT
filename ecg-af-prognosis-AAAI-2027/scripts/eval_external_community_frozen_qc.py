#!/usr/bin/env python3
"""Frozen old-SOTA ECG evaluation on the community cohort with a priori QC.

Primary analysis uses every feature-cache row with an eligible label.  The
only sensitivity subset is ``layout_flag == 'standard'``, a flag created by
the data pipeline before model inference.  No subset is selected from model
scores or outcomes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], score[idx]))
    if not aucs:
        return float("nan"), float("nan"), 0
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)), len(aucs)


def evaluate(frame: pd.DataFrame, label_col: str, n_boot: int, seed: int) -> dict:
    y = frame[label_col].astype(int).to_numpy()
    score = frame["score"].astype(float).to_numpy()
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    # Fewer than two events is an audit count, not a quantitative validation.
    valid = positives >= 2 and negatives >= 2
    lo, hi, successful = bootstrap_ci(y, score, n_boot, seed) if valid else (None, None, 0)
    return {
        "n": int(len(frame)),
        "positives": positives,
        "negatives": negatives,
        "quantitative_interpretable": valid,
        "auroc": float(roc_auc_score(y, score)) if valid else None,
        "auroc_ci_low": lo,
        "auroc_ci_high": hi,
        "auprc": float(average_precision_score(y, score)) if valid else None,
        "bootstrap_successful": successful,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "ecg-image-modeling/outputs/models/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq/best.pt",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=ROOT / "ecg-image-modeling/outputs/features/community_external_val",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "community_data_clean/cohort_manifest_with_three_labels.csv",
    )
    parser.add_argument("--label-col", choices=["prevalent_label", "incident_label"], required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--out-tag", required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_frozen_qc",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    diseases = ckpt["diseases"]
    ihd_idx = diseases.index("IHD")
    model = build_patch_head(
        ckpt["head_type"],
        cnn_channels=ckpt["cnn_channels"],
        n_conv_layers=ckpt["conv_layers"],
        mlp_hidden=ckpt["mlp_hidden"],
        n_diseases=len(diseases),
        n_onset_bins=len(ckpt["onset_bins"]) - 1,
        dropout=ckpt["dropout"],
        use_cls=ckpt["use_cls"],
        n_queries=ckpt.get("n_queries", 4),
        transformer_layers=ckpt.get("transformer_layers", 2),
        transformer_heads=ckpt.get("transformer_heads", 4),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    meta = pd.read_csv(args.feature_dir / "metadata.csv").reset_index().rename(columns={"index": "row_idx"})
    manifest = pd.read_csv(args.manifest, usecols=["ecg_id", "layout_flag"])
    manifest = manifest.drop_duplicates("ecg_id", keep="first")
    meta = meta.merge(manifest, on="ecg_id", how="left", validate="one_to_one")
    for col in ["prevalent_label", "incident_label"]:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    eligible = meta[args.label_col].notna()
    if args.label_col == "incident_label":
        # Strict at-risk cohort: exclude IHD already present at the ECG anchor.
        eligible &= meta["prevalent_label"].fillna(0).eq(0)
    frame = meta[eligible].copy().reset_index(drop=True)

    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")
    task_key = "prevalent_logits" if args.label_col == "prevalent_label" else "incident_logits"
    scores = []
    with torch.no_grad():
        for start in range(0, len(frame), args.batch_size):
            idx = frame.iloc[start : start + args.batch_size]["row_idx"].to_numpy()
            cls = torch.as_tensor(np.array(cls_arr[idx]), dtype=torch.float32, device=device)
            patches = torch.as_tensor(np.array(patches_arr[idx]), dtype=torch.float32, device=device)
            logits = model(cls, patches)[task_key][:, ihd_idx]
            scores.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
    frame["score"] = scores

    standard = frame[frame["layout_flag"].eq("standard")].copy()
    nonstandard = frame[~frame["layout_flag"].eq("standard")].copy()
    result = {
        "protocol": {
            "evaluation_only": True,
            "checkpoint": str(args.checkpoint),
            "primary_subset": "all eligible cached ECGs",
            "sensitivity_subset": "layout_flag == standard (flag set before inference)",
            "incident_eligibility": "prevalent_label == 0" if args.label_col == "incident_label" else "not applicable",
            "outcome_or_score_based_filtering": False,
        },
        "all_eligible_primary": evaluate(frame, args.label_col, args.n_boot, args.seed),
        "standard_layout_sensitivity": evaluate(standard, args.label_col, args.n_boot, args.seed + 1),
        "nonstandard_layout_audit": evaluate(nonstandard, args.label_col, args.n_boot, args.seed + 2),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.out_tag}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    frame[["eid", "ecg_id", "layout_flag", "prevalent_label", "incident_label", "score"]].to_csv(
        args.out_dir / f"{args.out_tag}_predictions.csv", index=False
    )
    pd.DataFrame(
        [{"scope": scope, **values} for scope, values in result.items() if scope != "protocol"]
    ).to_csv(args.out_dir / f"{args.out_tag}_metrics.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
