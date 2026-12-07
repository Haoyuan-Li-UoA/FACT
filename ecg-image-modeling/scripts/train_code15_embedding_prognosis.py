#!/usr/bin/env python3
"""Train CODE-15% prognosis heads on cached PULSE CLS image embeddings."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_auc(y: np.ndarray, p: np.ndarray, kind: str = "roc") -> float:
    if len(np.unique(y.astype(int))) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


class EmbeddingDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, cls: np.ndarray, label_col: str) -> None:
        self.df = frame.reset_index(drop=True)
        self.cls = cls
        self.label_col = label_col
        self.indices = self.df["feature_index"].astype(int).to_numpy()
        self.labels = self.df[label_col].astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        feat = torch.from_numpy(np.asarray(self.cls[self.indices[idx]], dtype=np.float32))
        row = self.df.iloc[idx]
        return feat, torch.tensor(self.labels[idx], dtype=torch.float32), int(row.exam_id), int(row.patient_id)


class MLP(nn.Module):
    def __init__(self, in_dim: int = 1024, hidden: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_sampler(frame: pd.DataFrame, label_col: str, target_pos_frac: float) -> WeightedRandomSampler | None:
    y = frame[label_col].astype(int).to_numpy()
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(y == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def train_epoch(model, loader, optimizer, device, pos_weight: torch.Tensor) -> float:
    model.train()
    losses = []
    for x, y, _, _ in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y, pos_weight=pos_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, loader, device) -> pd.DataFrame:
    model.eval()
    rows = []
    for x, y, exam_id, patient_id in tqdm(loader, desc="predict", leave=False):
        p = torch.sigmoid(model(x.to(device))).cpu().numpy()
        for eid, pid, yy, pp in zip(exam_id.tolist(), patient_id.tolist(), y.numpy(), p):
            rows.append({"exam_id": int(eid), "patient_id": int(pid), "label": int(yy), "score": float(pp)})
    return pd.DataFrame(rows)


def score_exam_level(pred: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = (
        pred.groupby(["exam_id", "patient_id"], as_index=False)
        .agg(label=("label", "max"), score=("score", "mean"), n_images=("score", "size"))
    )
    metrics = {
        "auroc": safe_auc(agg.label.to_numpy(), agg.score.to_numpy()),
        "auprc": safe_auc(agg.label.to_numpy(), agg.score.to_numpy(), "pr"),
        "positive_rate": float(agg.label.mean()),
        "n": int(len(agg)),
        "positives": int(agg.label.sum()),
        "image_rows": int(len(pred)),
    }
    return metrics, agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CODE-15% embedding prognosis head.")
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "modeling" / "outputs" / "features" / "code15_pulse_cls_lowq_5y_mortality")
    parser.add_argument("--label-col", default="death_5y")
    parser.add_argument("--tag", default="code15_pulse_cls_5y_mortality_lowq_mlp")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--train-pos-frac", type=float, default=0.30)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    meta = pd.read_csv(args.feature_dir / "metadata.csv", low_memory=False).reset_index(drop=True)
    meta["feature_index"] = np.arange(len(meta))
    cls = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    print(f"[code15-embed] feature_dir={args.feature_dir} rows={len(meta)} cls_shape={cls.shape} device={device}")
    print(f"[code15-embed] splits={meta['split'].value_counts().to_dict()}")
    print(f"[code15-embed] positives={meta.groupby('split')[args.label_col].sum().to_dict()}")
    if args.dry_run:
        return

    frames = {s: meta[meta.split == s].copy() for s in ["train", "val", "test"]}
    loaders = {}
    for split, frame in frames.items():
        ds = EmbeddingDataset(frame, cls, args.label_col)
        sampler = make_sampler(frame, args.label_col, args.train_pos_frac) if split == "train" else None
        loaders[split] = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(split == "train" and sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

    out_dir = ROOT / "modeling" / "outputs" / "code15" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    model = MLP(in_dim=cls.shape[1], hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    pos_weight = torch.tensor(1.0, device=device)
    best = -float("inf")
    bad = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, device, pos_weight)
        val_pred = predict(model, loaders["val"], device)
        val_metrics, _ = score_exam_level(val_pred)
        append_csv(out_dir / "history.csv", {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        score = val_metrics["auroc"]
        if np.isfinite(score) and score > best:
            best = score
            bad = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args), "val_metrics": val_metrics}, out_dir / "best.pt")
        else:
            bad += 1
        print(f"[code15-embed] epoch={epoch} loss={loss:.4f} val_auroc={score:.4f} best={best:.4f} bad={bad}/{args.patience}")
        if bad >= args.patience:
            break

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    metrics = {}
    preds = []
    for split in ["train", "val", "test"]:
        pred = predict(model, loaders[split], device)
        m, agg = score_exam_level(pred)
        agg["split"] = split
        metrics[split] = m
        preds.append(agg)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"[code15-embed] saved {out_dir}")


if __name__ == "__main__":
    main()
