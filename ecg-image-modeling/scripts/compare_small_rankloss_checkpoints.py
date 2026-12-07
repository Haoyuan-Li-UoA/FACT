#!/usr/bin/env python3
"""Evaluate several patch-head checkpoints on the same small held-out test
split, for the ranking-loss ablation comparison."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("__FACT_ROOT__/ecg-image-modeling")
sys.path.insert(0, str(ROOT.parent))
from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402

FEATURE_DIR = ROOT / "outputs/features/ihd_prevalent_small_rankloss"
CHECKPOINTS = {
    "baseline_bce (best.pt, auroc-selected)": ROOT / "outputs/models/ecg_patch_head_ihd_small_baseline_bce/best.pt",
    "rankloss (best.pt, auroc-selected)": ROOT / "outputs/models/ecg_patch_head_ihd_small_rankloss_hardneg/best.pt",
    "rankloss (best_capture.pt, capture-selected)": ROOT / "outputs/models/ecg_patch_head_ihd_small_rankloss_hardneg/best_capture.pt",
}


def capture_at_budget(y: np.ndarray, score: np.ndarray, budget: float) -> tuple[int, float]:
    k = max(1, int(round(len(y) * budget)))
    order = np.argsort(-score)
    top = y[order[:k]]
    return int(top.sum()), float(top.sum() / y.sum())


def bootstrap_ci_auroc(y, p, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(FEATURE_DIR / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    test_df = meta[meta.split == "test"].reset_index(drop=True)
    cls = np.load(FEATURE_DIR / "cls.npy", mmap_mode="r")
    patches = np.load(FEATURE_DIR / "patches.npy", mmap_mode="r")

    test_df["years_to_IHD"] = pd.to_numeric(test_df["years_to_IHD"], errors="coerce")
    y_eid = test_df.groupby("eid")["years_to_IHD"].first()
    label = (y_eid.notna() & (y_eid <= 0)).astype(int)

    print(f"test eids={len(label)} positives={int(label.sum())} ({label.mean():.4f})\n")
    results = {}
    for name, ckpt_path in CHECKPOINTS.items():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        diseases = ckpt["diseases"]
        ihd_idx = diseases.index("IHD")
        model = build_patch_head(
            ckpt["head_type"], cnn_channels=ckpt["cnn_channels"], n_conv_layers=ckpt["conv_layers"],
            mlp_hidden=ckpt["mlp_hidden"], n_diseases=len(diseases), n_onset_bins=len(ckpt["onset_bins"]) - 1,
            dropout=ckpt["dropout"], use_cls=ckpt["use_cls"], n_queries=ckpt.get("n_queries", 4),
            transformer_layers=ckpt.get("transformer_layers", 2), transformer_heads=ckpt.get("transformer_heads", 4),
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        scores = np.zeros(len(test_df))
        with torch.no_grad():
            for start in range(0, len(test_df), 256):
                idx = test_df["row_idx"].to_numpy()[start:start + 256]
                c = torch.as_tensor(np.asarray(cls[idx]), dtype=torch.float32, device=device)
                p = torch.as_tensor(np.asarray(patches[idx]), dtype=torch.float32, device=device)
                out = model(c, p)
                scores[start:start + 256] = torch.sigmoid(out["prevalent_logits"][:, ihd_idx]).cpu().numpy()
        test_df["_score"] = scores
        eid_score = test_df.groupby("eid")["_score"].mean().reindex(label.index)

        y = label.to_numpy()
        s = eid_score.to_numpy()
        auroc = roc_auc_score(y, s)
        auprc = average_precision_score(y, s)
        lo, hi = bootstrap_ci_auroc(y, s)
        cap1, sens1 = capture_at_budget(y, s, 0.01)
        cap5, sens5 = capture_at_budget(y, s, 0.05)
        cap10, sens10 = capture_at_budget(y, s, 0.10)
        results[name] = dict(auroc=auroc, auroc_ci=(lo, hi), auprc=auprc,
                              top1=(cap1, sens1), top5=(cap5, sens5), top10=(cap10, sens10),
                              epoch=int(ckpt["epoch"]), best_score=float(ckpt.get("best_score", float("nan"))))
        print(f"{name}  [epoch {ckpt['epoch']}]")
        print(f"  AUROC={auroc:.4f} (95% CI {lo:.4f}-{hi:.4f})  AUPRC={auprc:.4f}")
        print(f"  Top1%={cap1}/{int(label.sum())} ({sens1:.4f})  Top5%={cap5}/{int(label.sum())} ({sens5:.4f})  Top10%={cap10}/{int(label.sum())} ({sens10:.4f})\n")

    print("=== summary (Top-5% capture) ===")
    for name, r in results.items():
        print(f"{name}: AUROC={r['auroc']:.4f}  Top5%_captured={r['top5'][0]}  Top5%_sensitivity={r['top5'][1]:.4f}")


if __name__ == "__main__":
    main()
