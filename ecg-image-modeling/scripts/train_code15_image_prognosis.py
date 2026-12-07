#!/usr/bin/env python3
"""Train CODE-15% ECG-image prognosis model with the PULSE vision tower."""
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
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor


ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "external_data"
sys.path.insert(0, str(ROOT))

from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, ECGPulseEncoder  # noqa: E402


PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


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


class Code15ImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, processor: CLIPImageProcessor, label_col: str) -> None:
        self.df = frame.reset_index(drop=True)
        self.processor = processor
        self.label_col = label_col
        self.labels = self.df[label_col].astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["image_abs"]).convert("RGB")
        pixel = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return (
            pixel,
            torch.tensor(self.labels[idx], dtype=torch.float32),
            int(row["exam_id"]),
            int(row["patient_id"]),
        )


class BinaryHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.20) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_sampler(frame: pd.DataFrame, label_col: str, target_pos_frac: float) -> WeightedRandomSampler | None:
    y = frame[label_col].astype(int).to_numpy()
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(y == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def train_epoch(encoder, head, loader, optimizer, device, pos_weight: torch.Tensor) -> float:
    encoder.train()
    head.train()
    losses = []
    for pixels, y, _, _ in tqdm(loader, desc="train", leave=False):
        pixels = pixels.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = head(encoder(pixels))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(list(encoder.proj.parameters()) + list(head.parameters()), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(encoder, head, loader, device) -> pd.DataFrame:
    encoder.eval()
    head.eval()
    rows = []
    for pixels, y, exam_id, patient_id in tqdm(loader, desc="predict", leave=False):
        logits = head(encoder(pixels.to(device)))
        score = torch.sigmoid(logits).cpu().numpy()
        for eid, pid, yy, ss in zip(exam_id.tolist(), patient_id.tolist(), y.numpy(), score):
            rows.append({"exam_id": int(eid), "patient_id": int(pid), "label": int(yy), "score": float(ss)})
    return pd.DataFrame(rows)


def aggregate_and_score(pred: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = (
        pred.groupby(["exam_id", "patient_id"], as_index=False)
        .agg(label=("label", "max"), score=("score", "mean"), n_images=("score", "size"))
    )
    metrics = {
        "auroc": safe_auc(agg["label"].to_numpy(), agg["score"].to_numpy()),
        "auprc": safe_auc(agg["label"].to_numpy(), agg["score"].to_numpy(), "pr"),
        "positive_rate": float(agg["label"].mean()),
        "n": int(len(agg)),
        "positives": int(agg["label"].sum()),
        "image_rows": int(len(pred)),
    }
    return metrics, agg


def resolve_images(df: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    out = df.copy()

    def resolve(p: str) -> str:
        pp = Path(str(p))
        if pp.is_absolute():
            return str(pp)
        return str((project_root / pp).resolve())

    out["image_abs"] = out["image"].map(resolve)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CODE-15% ECG image prognosis model.")
    parser.add_argument("--manifest", type=Path, default=EXT / "code15_images_lowq_5y_mortality" / "manifest.csv")
    parser.add_argument("--label-col", default="death_5y")
    parser.add_argument("--eligible-col", default="death_5y_eligible")
    parser.add_argument("--tag", default="code15_image_pulse_5y_mortality_lowq")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pulse-path", type=Path, default=PULSE_PATH)
    parser.add_argument("--proj-dim", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-pos-frac", type=float, default=0.30)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    df = pd.read_csv(args.manifest, low_memory=False)
    df = resolve_images(df, ROOT)
    if args.eligible_col:
        df = df[pd.to_numeric(df[args.eligible_col], errors="coerce").fillna(0).astype(int) == 1].copy()
    df[args.label_col] = pd.to_numeric(df[args.label_col], errors="coerce").fillna(0).astype(int)

    missing = ~df["image_abs"].map(lambda x: Path(x).exists())
    if missing.any():
        raise FileNotFoundError(f"Missing image files: {int(missing.sum())}")

    print(f"[code15-img] device={device} manifest={args.manifest}")
    print(f"[code15-img] rows={len(df)} exams={df['exam_id'].nunique()} patients={df['patient_id'].nunique()}")
    print(f"[code15-img] images_by_split={df['split'].value_counts().to_dict()}")
    print(f"[code15-img] positives_by_split={df.groupby('split')[args.label_col].sum().to_dict()}")
    if args.dry_run:
        return

    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)
    loaders = {}
    frames = {}
    for split in ["train", "val", "test"]:
        frame = df[df["split"] == split].copy()
        frames[split] = frame
        ds = Code15ImageDataset(frame, processor, args.label_col)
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
    history_path = out_dir / "history.csv"
    best_path = out_dir / "best.pt"

    encoder = ECGPulseEncoder(args.pulse_path, proj_dim=args.proj_dim, freeze_vit=True).to(device)
    head = BinaryHead(args.proj_dim, hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.proj.parameters()) + list(head.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    if args.train_pos_frac > 0:
        pos_weight = torch.tensor(1.0, device=device)
        print(f"[code15-img] sampler target_pos_frac={args.train_pos_frac}; pos_weight=1")
    else:
        y_train = frames["train"][args.label_col].astype(int)
        n_pos = int(y_train.sum())
        n_neg = int((y_train == 0).sum())
        pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32)
        print(f"[code15-img] no sampler; pos_weight={float(pos_weight):.3f}")

    best_auc = -float("inf")
    bad = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(encoder, head, loaders["train"], optimizer, device, pos_weight)
        val_pred_img = predict(encoder, head, loaders["val"], device)
        val_metrics, _ = aggregate_and_score(val_pred_img)
        row = {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        append_csv(history_path, row)
        score = val_metrics["auroc"]
        improved = np.isfinite(score) and score > best_auc
        if improved:
            best_auc = score
            bad = 0
            torch.save(
                {
                    "epoch": epoch,
                    "proj": encoder.proj.state_dict(),
                    "head": head.state_dict(),
                    "args": vars(args),
                    "val_metrics": val_metrics,
                },
                best_path,
            )
        else:
            bad += 1
        print(f"[code15-img] epoch={epoch} loss={loss:.4f} val_auroc={score:.4f} best={best_auc:.4f} bad={bad}/{args.patience}")
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device)
    encoder.proj.load_state_dict(ckpt["proj"])
    head.load_state_dict(ckpt["head"])

    all_metrics = {}
    all_preds = []
    for split in ["train", "val", "test"]:
        pred_img = predict(encoder, head, loaders[split], device)
        metrics, pred_exam = aggregate_and_score(pred_img)
        pred_exam["split"] = split
        all_metrics[split] = metrics
        all_preds.append(pred_exam)

    metrics_path = out_dir / "metrics.json"
    preds_path = out_dir / "predictions.csv"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.concat(all_preds, ignore_index=True).to_csv(preds_path, index=False)
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[code15-img] saved {out_dir}")


if __name__ == "__main__":
    main()
