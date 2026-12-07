#!/usr/bin/env python3
"""Run the OLD SOTA multi-task checkpoint (trained on the original mixed
8-style image set: clean red grid, black grid, yellow scan, photocopy,
creased paper, report-header -- i.e. heavy visual augmentation) on the
community external validation cohort, for comparison against the new
traditional-style-only single-task models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402


def bootstrap_ci(y, p, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                         default=ROOT / "ecg-image-modeling/outputs/models/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq/best.pt")
    parser.add_argument("--label-col", required=True, choices=["prevalent_label", "incident_label"])
    parser.add_argument("--feature-dir", type=Path,
                         default=ROOT / "ecg-image-modeling/outputs/features/community_external_val")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    diseases = ckpt["diseases"]
    ihd_idx = diseases.index("IHD")

    model = build_patch_head(
        ckpt["head_type"], cnn_channels=ckpt["cnn_channels"], n_conv_layers=ckpt["conv_layers"],
        mlp_hidden=ckpt["mlp_hidden"], n_diseases=len(diseases), n_onset_bins=len(ckpt["onset_bins"]) - 1,
        dropout=ckpt["dropout"], use_cls=ckpt["use_cls"],
        n_queries=ckpt.get("n_queries", 4), transformer_layers=ckpt.get("transformer_layers", 2),
        transformer_heads=ckpt.get("transformer_heads", 4),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    meta = pd.read_csv(args.feature_dir / "metadata.csv").reset_index().rename(columns={"index": "row_idx"})
    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")

    task_key = "prevalent_logits" if args.label_col == "prevalent_label" else "incident_logits"
    scores = []
    batch = 128
    with torch.no_grad():
        for start in range(0, len(meta), batch):
            chunk = meta.iloc[start:start + batch]
            idx = chunk["row_idx"].to_numpy()
            cls_t = torch.as_tensor(np.array(cls_arr[idx]), dtype=torch.float32, device=device)
            patch_t = torch.as_tensor(np.array(patches_arr[idx]), dtype=torch.float32, device=device)
            out = model(cls_t, patch_t)
            logit = out[task_key][:, ihd_idx]
            scores.extend(torch.sigmoid(logit).cpu().numpy().tolist())
    meta["score"] = scores

    y = meta[args.label_col].astype(int).to_numpy()
    p = meta["score"].to_numpy()
    auroc = roc_auc_score(y, p)
    auprc = average_precision_score(y, p)
    lo, hi = bootstrap_ci(y, p)

    result = {
        "checkpoint": str(args.checkpoint), "label_col": args.label_col, "model": "old_sota_multitask_8style",
        "n": int(len(y)), "positives": int(y.sum()),
        "auroc": float(auroc), "auroc_ci_lo": lo, "auroc_ci_hi": hi, "auprc": float(auprc),
    }
    print(json.dumps(result, indent=2))

    out_path = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_external_validation.csv"
    row = pd.DataFrame([result])
    if out_path.exists():
        row = pd.concat([pd.read_csv(out_path), row], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(out_path, index=False)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
