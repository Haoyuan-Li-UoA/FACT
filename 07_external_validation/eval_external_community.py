#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Results and Discussion, RQ2 -- single-modality frozen
#                 inference on the external community cohort ("With clinical
#                 features reduced from 133 to 23, ECGs changed from rendered
#                 images to genuine archived scans, and all weights ...
#                 inherited directly from UKB").
# Produces      : external community single-modality (Clinical or ECG) columns feeding
#                 Table 1's external community T1/T2 rows, prior to fusion.
# Checklist ref : 4.9 (AUROC/AUPRC on the frozen external cohort).
# =============================================================================
"""Run a trained IHD prevalent/incident checkpoint on the community external
validation cohort (real clinical ECG scans, not UKB/CODE-15%) and report
AUROC/AUPRC against the matched ground-truth labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402


class BinaryHead(nn.Module):
    def __init__(self, encoder_head: nn.Module, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder_head = encoder_head
        self.out = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.out(self.encoder_head.encode(cls, patches)).squeeze(-1)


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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--label-col", required=True, choices=["prevalent_label", "incident_label"])
    parser.add_argument("--feature-dir", type=Path,
                         default=ROOT / "ecg-image-modeling/outputs/features/community_external_val")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("args", {})
    base = build_patch_head(
        cfg.get("head_type", "cnn"), cnn_channels=int(cfg.get("cnn_channels", 256)),
        n_conv_layers=int(cfg.get("conv_layers", 2)), mlp_hidden=int(cfg.get("mlp_hidden", 256)),
        n_diseases=1, n_onset_bins=2, dropout=float(cfg.get("dropout", 0.15)),
        use_cls=not cfg.get("no_cls", False), n_queries=int(cfg.get("n_queries", 4)),
        transformer_layers=int(cfg.get("transformer_layers", 2)), transformer_heads=int(cfg.get("transformer_heads", 4)),
    )
    model = BinaryHead(base, hidden_dim=int(cfg.get("mlp_hidden", 256)), dropout=float(cfg.get("dropout", 0.15))).to(device)
    model.load_state_dict(ckpt["patch_head"])
    model.eval()

    meta = pd.read_csv(args.feature_dir / "metadata.csv").reset_index().rename(columns={"index": "row_idx"})
    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")

    scores = []
    batch = 128
    with torch.no_grad():
        for start in range(0, len(meta), batch):
            chunk = meta.iloc[start:start + batch]
            idx = chunk["row_idx"].to_numpy()
            cls_t = torch.as_tensor(np.array(cls_arr[idx]), dtype=torch.float32, device=device)
            patch_t = torch.as_tensor(np.array(patches_arr[idx]), dtype=torch.float32, device=device)
            logit = model(cls_t, patch_t)
            scores.extend(torch.sigmoid(logit).cpu().numpy().tolist())
    meta["score"] = scores

    y = meta[args.label_col].astype(int).to_numpy()
    p = meta["score"].to_numpy()
    auroc = roc_auc_score(y, p)
    auprc = average_precision_score(y, p)
    lo, hi = bootstrap_ci(y, p)

    result = {
        "checkpoint": str(args.checkpoint), "label_col": args.label_col,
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

    pred_path = ROOT / f"ecg-af-prognosis-AAAI-2027/experiments/results/community_predictions_{args.label_col}.csv"
    meta[["eid", "ecg_id", args.label_col, "score"]].to_csv(pred_path, index=False)
    print(f"wrote {out_path} and {pred_path}")


if __name__ == "__main__":
    main()
