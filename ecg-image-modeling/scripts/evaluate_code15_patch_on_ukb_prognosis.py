#!/usr/bin/env python3
"""External validation of a CODE-trained patch head on UKB ECG prognosis cohorts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402
from modeling.scripts.train_code15_image_patch_prognosis import BinaryPatchHead  # noqa: E402


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_auc(y: np.ndarray, p: np.ndarray, kind: str = "roc") -> float:
    y = y.astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, p))
    return float(average_precision_score(y, p))


class UKBPatchDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, cls: np.ndarray, patches: np.ndarray, label_col: str) -> None:
        self.df = frame.reset_index(drop=True)
        self.cls = cls
        self.patches = patches
        self.labels = pd.to_numeric(self.df[label_col], errors="coerce").fillna(0).astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row_idx = int(self.df.iloc[idx]["row_idx"])
        return (
            torch.as_tensor(np.array(self.cls[row_idx], copy=True), dtype=torch.float32),
            torch.as_tensor(np.array(self.patches[row_idx], copy=True), dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            int(self.df.iloc[idx]["eid"]),
        )


def build_head(args) -> BinaryPatchHead:
    base = build_patch_head(
        args.head_type,
        cnn_channels=args.cnn_channels,
        n_conv_layers=args.conv_layers,
        mlp_hidden=args.mlp_hidden,
        n_diseases=1,
        n_onset_bins=2,
        dropout=args.dropout,
        use_cls=not args.no_cls,
        n_queries=args.n_queries,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
    )
    return BinaryPatchHead(base, hidden_dim=args.mlp_hidden, dropout=args.dropout)


def load_task_frame(feature_dir: Path, labels_path: Path, task: str, horizon: int) -> pd.DataFrame:
    meta = pd.read_csv(feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    labels = pd.read_csv(labels_path, low_memory=False)
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce")
    labels["eid"] = pd.to_numeric(labels["eid"], errors="coerce")
    task = task.upper()
    cohort_col = f"{task}_ecg_prognosis_cohort"
    label_col = f"{task}_ecg_prog_death_{horizon}y"
    eligible_col = f"{label_col}_eligible"
    keep = ["eid", cohort_col, label_col, eligible_col]
    df = meta.merge(labels[keep], on="eid", how="inner")
    cohort = pd.to_numeric(df[cohort_col], errors="coerce").fillna(0).astype(int) == 1
    eligible = pd.to_numeric(df[eligible_col], errors="coerce").fillna(0).astype(int) == 1
    df = df[cohort & eligible].copy()
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int)
    return df


@torch.no_grad()
def predict(head: BinaryPatchHead, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    head.eval()
    rows = []
    for cls, patches, y, eids in tqdm(loader, desc="ukb-external", leave=False):
        logits = head(cls.to(device, non_blocking=True), patches.to(device, non_blocking=True))
        scores = torch.sigmoid(logits).cpu().numpy()
        for eid, yy, ss in zip(eids.tolist(), y.numpy(), scores):
            rows.append({"eid": int(eid), "label": int(yy), "score": float(ss)})
    return pd.DataFrame(rows)


def aggregate_and_score(pred: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = pred.groupby("eid", as_index=False).agg(label=("label", "max"), score=("score", "mean"), image_rows=("score", "size"))
    metrics = {
        "auroc": safe_auc(agg["label"].to_numpy(), agg["score"].to_numpy()),
        "auprc": safe_auc(agg["label"].to_numpy(), agg["score"].to_numpy(), "pr"),
        "positive_rate": float(agg["label"].mean()) if len(agg) else float("nan"),
        "n_eids": int(len(agg)),
        "positives": int(agg["label"].sum()) if len(agg) else 0,
        "image_rows": int(len(pred)),
    }
    return metrics, agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CODE-trained patch head on UKB AF/IHD ECG prognosis death labels.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "modeling/outputs/features/pulse_patch_lowq")
    parser.add_argument("--labels", type=Path, default=ROOT / "ukb_all/ecg_af_ihd_prognosis_labels.csv")
    parser.add_argument("--tasks", nargs="+", choices=["AF", "IHD", "af", "ihd"], default=["AF", "IHD"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--head-type", choices=["attention", "cnn", "multiscale", "transformer", "lead"], default="cnn")
    parser.add_argument("--cnn-channels", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=2)
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--n-queries", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--no-cls", action="store_true")
    args = parser.parse_args()

    device = get_device(args.device)
    cls = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches = np.load(args.feature_dir / "patches.npy", mmap_mode="r")
    ckpt = torch.load(args.checkpoint_dir / "best.pt", map_location=device)
    head = build_head(args).to(device)
    head.load_state_dict(ckpt["patch_head"])
    print(f"[ukb-external] loaded checkpoint epoch={ckpt.get('epoch')} from {args.checkpoint_dir}")

    metrics_all = {}
    preds_all = []
    for task in [t.upper() for t in args.tasks]:
        label_col = f"{task}_ecg_prog_death_{args.horizon}y"
        df = load_task_frame(args.feature_dir, args.labels, task, args.horizon)
        print(
            f"[ukb-external:{task}] rows={len(df)} eids={df['eid'].nunique()} "
            f"positives={int(df.drop_duplicates('eid')[label_col].sum())}"
        )
        ds = UKBPatchDataset(df, cls, patches, label_col)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
        pred = predict(head, loader, device)
        metrics, agg = aggregate_and_score(pred)
        metrics_all[task] = metrics
        agg["task"] = task
        preds_all.append(agg)

    out_metrics = args.checkpoint_dir / f"ukb_external_{args.horizon}y_death_metrics.json"
    out_preds = args.checkpoint_dir / f"ukb_external_{args.horizon}y_death_predictions.csv"
    out_metrics.write_text(json.dumps(metrics_all, indent=2), encoding="utf-8")
    pd.concat(preds_all, ignore_index=True).to_csv(out_preds, index=False)
    print(json.dumps(metrics_all, indent=2))
    print(f"[ukb-external] saved {out_metrics}")


if __name__ == "__main__":
    main()
