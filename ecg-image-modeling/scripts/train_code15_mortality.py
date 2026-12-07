#!/usr/bin/env python3
"""Train a CODE-15%-only ECG mortality baseline."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "external_data"


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def safe_auc(y: np.ndarray, p: np.ndarray, kind: str = "roc") -> float:
    if len(np.unique(y.astype(int))) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


class Code15Dataset(Dataset):
    def __init__(self, frame: pd.DataFrame, raw_dir: Path, horizon: int) -> None:
        self.df = frame.reset_index(drop=True)
        self.raw_dir = raw_dir
        self.horizon = horizon
        self.labels = self.df[f"death_{horizon}y"].astype(np.float32).to_numpy()
        self.files: dict[str, h5py.File] = {}
        self.index_maps: dict[str, dict[int, int]] = {}
        for trace_file in sorted(self.df["trace_file"].unique()):
            path = self.raw_dir / trace_file
            with h5py.File(path, "r") as h5:
                ids = h5["exam_id"][:]
            self.index_maps[trace_file] = {int(exam_id): i for i, exam_id in enumerate(ids)}

    def __len__(self) -> int:
        return len(self.df)

    def _file(self, trace_file: str) -> h5py.File:
        if trace_file not in self.files:
            self.files[trace_file] = h5py.File(self.raw_dir / trace_file, "r")
        return self.files[trace_file]

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        trace_file = str(row["trace_file"])
        exam_id = int(row["exam_id"])
        trace_idx = self.index_maps[trace_file][exam_id]
        x = self._file(trace_file)["tracings"][trace_idx].astype(np.float32)  # (4096, 12)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x.T  # (12, 4096)
        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True)
        x = (x - mean) / np.maximum(std, 1e-3)
        return torch.from_numpy(x), torch.tensor(self.labels[idx], dtype=torch.float32), int(exam_id)


class ECG1DCNN(nn.Module):
    def __init__(self, channels: int = 96, dropout: float = 0.20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        blocks = []
        ch = channels
        for out_ch in [channels, channels * 2, channels * 2, channels * 4]:
            blocks.extend(
                [
                    nn.Conv1d(ch, out_ch, kernel_size=9, stride=2, padding=4, bias=False),
                    nn.BatchNorm1d(out_ch),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            ch = out_ch
        self.conv = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.LayerNorm(ch),
            nn.Dropout(dropout),
            nn.Linear(ch, ch // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ch // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(self.stem(x))).squeeze(-1)


def make_sampler(frame: pd.DataFrame, horizon: int, target_pos_frac: float) -> WeightedRandomSampler | None:
    y = frame[f"death_{horizon}y"].astype(int).to_numpy()
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(y == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def evaluate(model, loader, device) -> tuple[dict, pd.DataFrame]:
    model.eval()
    rows = []
    with torch.no_grad():
        for x, y, exam_id in tqdm(loader, desc="predict", leave=False):
            logits = model(x.to(device))
            p = torch.sigmoid(logits).cpu().numpy()
            for eid, yy, pp in zip(exam_id.tolist(), y.numpy(), p):
                rows.append({"exam_id": int(eid), "label": int(yy), "score": float(pp)})
    pred = pd.DataFrame(rows)
    metrics = {
        "auroc": safe_auc(pred["label"].to_numpy(), pred["score"].to_numpy()),
        "auprc": safe_auc(pred["label"].to_numpy(), pred["score"].to_numpy(), "pr"),
        "positive_rate": float(pred["label"].mean()),
        "n": int(len(pred)),
        "positives": int(pred["label"].sum()),
    }
    return metrics, pred


def train_epoch(model, loader, optimizer, device, pos_weight: torch.Tensor) -> float:
    model.train()
    losses = []
    for x, y, _ in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y, pos_weight=pos_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CODE-15%-only ECG mortality model.")
    parser.add_argument("--manifest", type=Path, default=EXT / "code15_manifests" / "code15_mortality_manifest.csv")
    parser.add_argument("--raw-dir", type=Path, default=EXT / "code15_raw" / "extracted")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--trace-files", nargs="*", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--train-pos-frac", type=float, default=0.30)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="code15_mortality_5y_cnn")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    df = pd.read_csv(args.manifest, low_memory=False)
    if args.trace_files:
        df = df[df["trace_file"].isin(args.trace_files)].copy()
    else:
        df = df[df["trace_file_extracted"]].copy()
    elig = df[f"death_{args.horizon}y_eligible"] == 1
    df = df[elig].copy()
    print(f"[code15] device={device} rows={len(df)} trace_files={sorted(df['trace_file'].unique().tolist())}")
    print(f"[code15] splits={df['split'].value_counts().to_dict()} positives={df.groupby('split')[f'death_{args.horizon}y'].sum().to_dict()}")
    if args.dry_run:
        return

    loaders = {}
    eval_loaders = {}
    frames = {}
    for split in ["train", "val", "test"]:
        frame = df[df["split"] == split].copy()
        frames[split] = frame
        ds = Code15Dataset(frame, args.raw_dir, args.horizon)
        sampler = make_sampler(frame, args.horizon, args.train_pos_frac) if split == "train" else None
        loaders[split] = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(split == "train" and sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        eval_loaders[split] = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

    model = ECG1DCNN(channels=args.channels, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    y_train = frames["train"][f"death_{args.horizon}y"].astype(float)
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(float(y_train.sum()), 1.0)], dtype=torch.float32, device=device)
    if args.train_pos_frac > 0:
        pos_weight = torch.ones_like(pos_weight)

    out_dir = ROOT / "modeling" / "outputs" / "code15" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    history_path = out_dir / "history.csv"
    best_score = -float("inf")
    bad = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, device, pos_weight)
        val_metrics, _ = evaluate(model, loaders["val"], device)
        append_csv(history_path, {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        score = float(val_metrics["auroc"])
        if score > best_score + 5e-4:
            best_score = score
            bad = 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "args": vars(args), "best_score": best_score}, best_path)
        else:
            bad += 1
        print(f"[code15] epoch={epoch} loss={loss:.4f} val_auroc={score:.4f} best={best_score:.4f} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    all_metrics = {}
    pred_frames = []
    for split, loader in eval_loaders.items():
        metrics, pred = evaluate(model, loader, device)
        all_metrics[split] = metrics
        pred["split"] = split
        pred_frames.append(pred)
    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.concat(pred_frames, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[code15] saved {out_dir}")


if __name__ == "__main__":
    main()
