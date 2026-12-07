#!/usr/bin/env python3
"""Evaluate frozen ECG patch-head checkpoints by pre-specified image style.

This is evaluation-only: it never fits weights, selects a checkpoint, or
chooses an augmentation from test performance.  Style 4 is locked a priori as
the stress condition because the renderer defines it as the 3x4+1 layout with
added Gaussian noise.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402


class BinaryHead(nn.Module):
    def __init__(self, encoder_head: nn.Module, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder_head = encoder_head
        self.out = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.out(self.encoder_head.encode(cls, patches)).squeeze(-1)


def parse_style(path: object) -> int | None:
    match = re.search(r"_s([1-8])\.(?:jpg|jpeg|png)$", str(path), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def build_labels(meta: pd.DataFrame, task: str, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    years = pd.to_numeric(meta["years_to_IHD"], errors="coerce").to_numpy(float)
    prevalent = np.isfinite(years) & (years <= 0)
    if task == "prevalent":
        return prevalent.astype(int), np.ones(len(meta), dtype=bool)
    incident = np.isfinite(years) & (years > 0) & (years <= horizon)
    return incident.astype(int), ~prevalent


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, int]:
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], score[idx]))
    if not values:
        return float("nan"), float("nan"), 0
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), len(values)


def metrics(frame: pd.DataFrame, n_boot: int, seed: int) -> dict:
    agg = frame.groupby("eid", as_index=False).agg(
        label=("label", "max"), score=("score", "mean"), image_rows=("score", "size")
    )
    y = agg["label"].to_numpy(int)
    score = agg["score"].to_numpy(float)
    valid = len(np.unique(y)) == 2
    lo, hi, successful = bootstrap_ci(y, score, n_boot, seed)
    return {
        "n_eids": int(len(agg)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "image_rows": int(len(frame)),
        "auroc": float(roc_auc_score(y, score)) if valid else float("nan"),
        "auroc_ci_low": lo,
        "auroc_ci_high": hi,
        "auprc": float(average_precision_score(y, score)) if valid else float("nan"),
        "bootstrap_successful": successful,
    }


def load_model(checkpoint: Path, model_type: str, device: torch.device, task: str):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if model_type == "auto":
        model_type = "single_task" if "patch_head" in ckpt else "multitask"

    if model_type == "single_task":
        config_path = checkpoint.parent / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Single-task checkpoint requires {config_path}")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        hidden = int(cfg.get("mlp_hidden", 256))
        dropout = float(cfg.get("dropout", 0.15))
        base = build_patch_head(
            cfg.get("head_type", "cnn"),
            cnn_channels=int(cfg.get("cnn_channels", 256)),
            n_conv_layers=int(cfg.get("conv_layers", 2)),
            mlp_hidden=hidden,
            n_diseases=1,
            n_onset_bins=2,
            dropout=dropout,
            use_cls=not bool(cfg.get("no_cls", False)),
            n_queries=int(cfg.get("n_queries", 4)),
            transformer_layers=int(cfg.get("transformer_layers", 2)),
            transformer_heads=int(cfg.get("transformer_heads", 4)),
        )
        model = BinaryHead(base, hidden_dim=hidden, dropout=dropout).to(device)
        model.load_state_dict(ckpt["patch_head"])

        def score_fn(cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(model(cls, patches))

    elif model_type == "multitask":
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
        key = "prevalent_logits" if task == "prevalent" else "incident_logits"

        def score_fn(cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(model(cls, patches)[key][:, ihd_idx])

    else:
        raise ValueError(model_type)
    model.eval()
    return model, score_fn, model_type


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "ecg-image-modeling/outputs/features/ihd_previnc_full")
    parser.add_argument("--task", choices=["prevalent", "incident"], required=True)
    parser.add_argument("--model-type", choices=["auto", "single_task", "multitask"], default="auto")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--hard-style", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--out-tag", required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/style_stress")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    meta = pd.read_csv(args.feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    meta["style"] = meta["image"].map(parse_style)
    if meta["style"].isna().any():
        raise ValueError(f"Could not parse style for {int(meta['style'].isna().sum())} rows")
    meta["style"] = meta["style"].astype(int)
    label, eligible = build_labels(meta, args.task, args.horizon)
    meta["label"] = label
    frame = meta[(meta["split"] == "test") & eligible].copy().reset_index(drop=True)

    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")
    model, score_fn, resolved_type = load_model(args.checkpoint, args.model_type, device, args.task)

    scores = []
    with torch.no_grad():
        for start in range(0, len(frame), args.batch_size):
            idx = frame.iloc[start : start + args.batch_size]["row_idx"].to_numpy()
            cls = torch.as_tensor(np.array(cls_arr[idx]), dtype=torch.float32, device=device)
            patches = torch.as_tensor(np.array(patches_arr[idx]), dtype=torch.float32, device=device)
            scores.extend(score_fn(cls, patches).float().cpu().numpy().tolist())
    frame["score"] = scores

    by_style = {}
    for style, part in frame.groupby("style"):
        by_style[str(int(style))] = metrics(part, args.n_boot, args.seed + int(style))
    result = {
        "protocol": {
            "evaluation_only": True,
            "checkpoint": str(args.checkpoint),
            "resolved_model_type": resolved_type,
            "task": args.task,
            "feature_dir": str(args.feature_dir),
            "hard_style_locked_before_scoring": args.hard_style,
            "hard_style_definition": "traditional 3x4+1 red grid/black trace with Gaussian noise",
            "warning": "Per-style negative eid sets differ because positive disease eids have all four styles while sampled negatives have one deterministic style.",
        },
        "all_styles_aggregated": metrics(frame, args.n_boot, args.seed),
        "hard_style": by_style.get(str(args.hard_style)),
        "by_style": by_style,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.out_tag}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    frame[["eid", "image", "style", "label", "score"]].to_csv(
        args.out_dir / f"{args.out_tag}_image_predictions.csv", index=False
    )
    rows = []
    for scope, values in [("all_styles_aggregated", result["all_styles_aggregated"]), (f"style_{args.hard_style}_locked_hard", result["hard_style"])]:
        if values is not None:
            rows.append({"scope": scope, **values})
    rows.extend({"scope": f"style_{style}", **values} for style, values in by_style.items())
    pd.DataFrame(rows).to_csv(args.out_dir / f"{args.out_tag}_metrics.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
