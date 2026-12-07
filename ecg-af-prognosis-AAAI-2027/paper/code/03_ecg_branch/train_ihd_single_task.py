#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-ECG" (training procedure). Despite the
#                 filename, this trainer is disease-agnostic: --disease
#                 {IHD,AF} selects the label column, so the same script
#                 produces both the IHD T1/T2 "FACT-ECG" rows of Table 1 and
#                 the AF T1/T2 ECG columns of Table 3 (the AF appendix
#                 experiment reuses this exact code path, unchanged).
# Produces      : one independent checkpoint per {task, disease}; T3 (IHD
#                 death prognosis) instead uses the CODE-15% -> UKB two-stage
#                 pipeline in 04_prognosis_branch_t3/.
# Checklist ref : 4.7 (seed=42), 4.13 (cnn_channels=256, conv_layers=2,
#                 batch_size=256, lr=1e-4, weight_decay=1e-4, dropout=0.15,
#                 epochs<=40, patience=8, train_pos_frac=0.30, AMP enabled).
# =============================================================================
"""Train a single-task binary ECG patch head for IHD prevalent OR IHD 5y
incident -- two independent models, not one shared multi-task head.

Labels are derived from years_to_IHD (negative/zero = prevalent at ECG time,
positive = incident after ECG), matching the convention used by
ecg-image-modeling/scripts/train_ecg_patch_head.py, but each task gets its
own model/optimizer/checkpoint instead of a shared multi-task head.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402


def get_device(name: str) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_labels(df: pd.DataFrame, disease: str, task: str, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (label, eligible_mask). task='prevalent': label=1 if diagnosed
    at/before ECG. task='incident': label=1 if diagnosed within `horizon`
    years after ECG; eligible excludes prevalent-at-ECG people."""
    y = pd.to_numeric(df.get(f"years_to_{disease}"), errors="coerce").to_numpy(np.float32)
    has_record = np.isfinite(y)
    prevalent = has_record & (y <= 0)
    if task == "prevalent":
        label = prevalent.astype(np.float32)
        eligible = np.ones(len(df), dtype=np.float32)
    elif task == "incident":
        incident = has_record & (y > 0) & (y <= horizon)
        label = incident.astype(np.float32)
        eligible = (~prevalent).astype(np.float32)
    else:
        raise ValueError(task)
    return label, eligible


class SingleTaskDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cls: np.ndarray, patches: np.ndarray, label: np.ndarray) -> None:
        self.df = df.reset_index(drop=True)
        self.cls = cls
        self.patches = patches
        self.label = label.astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row_idx = int(self.df.iloc[idx]["row_idx"])
        return (
            torch.as_tensor(np.array(self.cls[row_idx], copy=True), dtype=torch.float32),
            torch.as_tensor(np.array(self.patches[row_idx], copy=True), dtype=torch.float32),
            torch.tensor(self.label[idx], dtype=torch.float32),
            int(self.df.iloc[idx]["eid"]),
        )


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


def make_sampler(labels: np.ndarray, target_pos_frac: float) -> WeightedRandomSampler | None:
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def make_loader(ds, batch_size, num_workers, device, sampler=None, shuffle=False):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
                       num_workers=num_workers, pin_memory=device.type == "cuda", persistent_workers=num_workers > 0)


def aggregate_and_score(rows: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = rows.groupby("eid", as_index=False).agg(label=("label", "max"), score=("score", "mean"), image_rows=("score", "size"))
    y = agg["label"].to_numpy(int)
    s = agg["score"].to_numpy(float)
    metrics = {
        "auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "n_eids": int(len(agg)), "positives": int(np.sum(y)) if len(y) else 0, "image_rows": int(len(rows)),
    }
    return metrics, agg


@torch.no_grad()
def predict(model, loader, device, use_amp) -> pd.DataFrame:
    model.eval()
    rows = []
    for cls, patches, y, eids in tqdm(loader, desc="predict", leave=False):
        cls, patches = cls.to(device, non_blocking=True), patches.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            score = torch.sigmoid(model(cls, patches)).float().cpu().numpy()
        for eid, yy, ss in zip(eids.tolist(), y.numpy(), score):
            rows.append({"eid": int(eid), "label": int(yy), "score": float(ss)})
    return pd.DataFrame(rows)


def train_epoch(model, loader, optimizer, scaler, device, pos_weight, use_amp) -> float:
    model.train()
    losses = []
    for cls, patches, y, _ in tqdm(loader, desc="train", leave=False):
        cls, patches, y = cls.to(device, non_blocking=True), patches.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = nn.functional.binary_cross_entropy_with_logits(model(cls, patches), y, pos_weight=pos_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--disease", default="IHD")
    parser.add_argument("--task", choices=["prevalent", "incident"], required=True)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-root", type=Path, default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/models")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--head-type", choices=["attention", "cnn", "multiscale", "transformer", "lead"], default="cnn")
    parser.add_argument("--cnn-channels", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=2)
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--n-queries", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--no-cls", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-pos-frac", type=float, default=0.30)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--selection-metric", choices=["auprc", "auroc"], default="auroc")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    meta = pd.read_csv(args.feature_dir / "metadata.csv").reset_index().rename(columns={"index": "row_idx"})
    label, eligible = build_labels(meta, args.disease, args.task, args.horizon)
    meta = meta[eligible == 1].reset_index(drop=True)
    label = label[eligible == 1]

    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")

    out_dir = args.out_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config.json", {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()})

    frames, labels_by_split = {}, {}
    for split in ["train", "val", "test"]:
        mask = (meta["split"] == split).to_numpy()
        frames[split] = meta[mask].reset_index(drop=True)
        labels_by_split[split] = label[mask]
        eid_frame = frames[split].drop_duplicates("eid")
        pos_eids = int(pd.Series(labels_by_split[split]).groupby(frames[split]["eid"]).max().sum())
        print(f"[{args.task}] {split}: rows={len(frames[split])} eids={eid_frame['eid'].nunique()} positive_eids={pos_eids}")

    datasets = {s: SingleTaskDataset(frames[s], cls_arr, patches_arr, labels_by_split[s]) for s in ["train", "val", "test"]}
    sampler = make_sampler(labels_by_split["train"], args.train_pos_frac)
    if sampler is not None:
        pos_weight = torch.tensor(1.0, device=device)
    else:
        n_pos, n_neg = int(labels_by_split["train"].sum()), int((labels_by_split["train"] == 0).sum())
        pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32)

    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, args.num_workers, device, sampler=sampler),
        "val": make_loader(datasets["val"], args.batch_size, args.num_workers, device),
        "test": make_loader(datasets["test"], args.batch_size, args.num_workers, device),
    }

    base = build_patch_head(args.head_type, cnn_channels=args.cnn_channels, n_conv_layers=args.conv_layers,
                             mlp_hidden=args.mlp_hidden, n_diseases=1, n_onset_bins=2, dropout=args.dropout,
                             use_cls=not args.no_cls, n_queries=args.n_queries,
                             transformer_layers=args.transformer_layers, transformer_heads=args.transformer_heads)
    model = BinaryHead(base, hidden_dim=args.mlp_hidden, dropout=args.dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history_path, best_path = out_dir / "history.csv", out_dir / "best.pt"
    best_score, bad = -float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, scaler, device, pos_weight, use_amp)
        val_pred = predict(model, loaders["val"], device, use_amp)
        val_metrics, _ = aggregate_and_score(val_pred)
        score = val_metrics[args.selection_metric]
        append_csv(history_path, {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        improved = np.isfinite(score) and score > best_score + args.min_delta
        if improved:
            best_score, bad = score, 0
            torch.save({"epoch": epoch, "patch_head": model.state_dict(), "val_metrics": val_metrics}, best_path)
        else:
            bad += 1
        print(f"[{args.task}] epoch={epoch} loss={loss:.4f} val_auroc={val_metrics['auroc']:.4f} "
              f"val_auprc={val_metrics['auprc']:.4f} best_{args.selection_metric}={best_score:.4f} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["patch_head"])
    print(f"[{args.task}] loaded best epoch={ckpt.get('epoch')}")

    metrics, preds = {}, []
    for split in ["train", "val", "test"]:
        pred_img = predict(model, loaders[split], device, use_amp)
        split_metrics, pred_eid = aggregate_and_score(pred_img)
        pred_eid["split"] = split
        metrics[split] = split_metrics
        preds.append(pred_eid)
    save_json(out_dir / "metrics.json", metrics)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"[{args.task}] saved {out_dir}")


if __name__ == "__main__":
    main()
