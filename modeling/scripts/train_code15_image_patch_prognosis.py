#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-ECG" -- "For the prognostic task we use
#                 E_ecg^prog, fine-tuned on CODE-15% under all-cause mortality
#                 supervision, yielding h_i^{ecg,prog}." This script is STAGE
#                 1 of that two-stage sequential transfer (CODE-15% pretrain).
#                 Stage 2 is finetune_code15_patch_on_ukb_prognosis.py.
# Produces      : the CODE-15%-pretrained ECG patch head consumed by stage 2;
#                 feeds the UKB T3 "FACT-ECG" row of Table 1 (0.757 AUROC).
# Checklist ref : 4.13 (CODE-15% pretrain stage: epochs<=5, lr=1e-4,
#                 weight_decay=1e-4, dropout=0.15, batch_size=64,
#                 positive-resampling target=0.20, seed=42).
# =============================================================================
"""Train CODE-15% mortality prognosis with the strongest ECG patch-head recipe.

This mirrors the UKB ECG-only best baseline:
PULSE full patch tokens + CNN2 c256 head + CLS + target positive fraction 0.20.

For CODE-15% we stream frozen PULSE patch tokens from images instead of caching
all patch embeddings, because the full 113k-image patch cache is roughly 125GB.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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
EXT = Path(os.environ.get("FACT_EXTERNAL_DATA_ROOT", ROOT.parent / "external_data"))
sys.path.insert(0, str(ROOT))

from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402
from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, ECGPulseEncoder  # noqa: E402


PULSE_PATH = Path.home() / ".cache/huggingface/hub/models--PULSE-ECG--PULSE-7B/snapshots/3b497b425ade2717f76ba0b14202823b83668011"


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def jsonable_args(args: argparse.Namespace) -> dict:
    out = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


class Code15PatchImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, processor: CLIPImageProcessor, label_col: str) -> None:
        self.df = frame.reset_index(drop=True)
        self.processor = processor
        self.label_col = label_col
        self.labels = self.df[label_col].astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.open(row["image_abs"]).convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        return (
            pixels,
            torch.tensor(self.labels[idx], dtype=torch.float32),
            int(row["exam_id"]),
            int(row["patient_id"]),
        )


class BinaryPatchHead(nn.Module):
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


class PulsePatchPrognosisModel(nn.Module):
    def __init__(self, pulse_path: Path, patch_head: nn.Module) -> None:
        super().__init__()
        self.encoder = ECGPulseEncoder(pulse_path, freeze_vit=True)
        self.patch_head = patch_head

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        cls, patches = self.encoder.encode_raw(pixels)
        return self.patch_head(cls, patches)


def resolve_images(df: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    out = df.copy()

    def resolve(path: str) -> str:
        p = Path(str(path))
        if p.is_absolute():
            return str(p)
        return str((project_root / p).resolve())

    out["image_abs"] = out["image"].map(resolve)
    return out


def make_sampler(frame: pd.DataFrame, label_col: str, target_pos_frac: float) -> WeightedRandomSampler | None:
    y = frame[label_col].astype(int).to_numpy()
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(y == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def maybe_limit(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if limit <= 0 or len(frame) <= limit:
        return frame
    pos = frame[frame["is_positive_task_sample"].astype(bool)]
    neg = frame[~frame["is_positive_task_sample"].astype(bool)]
    n_pos = min(len(pos), max(1, int(limit * 0.5)))
    n_neg = max(0, limit - n_pos)
    parts = []
    if n_pos:
        parts.append(pos.sample(n=n_pos, random_state=seed))
    if n_neg:
        parts.append(neg.sample(n=min(len(neg), n_neg), random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_loaders(df: pd.DataFrame, processor: CLIPImageProcessor, args, device: torch.device):
    loaders: dict[str, DataLoader] = {}
    frames: dict[str, pd.DataFrame] = {}
    limits = {"train": args.max_train_rows, "val": args.max_val_rows, "test": args.max_test_rows}
    for split in ["train", "val", "test"]:
        frame = df[df["split"] == split].copy().reset_index(drop=True)
        frame = maybe_limit(frame, int(limits[split]), args.seed)
        frames[split] = frame
        ds = Code15PatchImageDataset(frame, processor, args.label_col)
        sampler = make_sampler(frame, args.label_col, args.train_pos_frac) if split == "train" else None
        loaders[split] = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(split == "train" and sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
    return loaders, frames


def train_epoch(model, loader, optimizer, scaler, device, pos_weight: torch.Tensor, use_amp: bool) -> float:
    model.train()
    model.encoder.vit.eval()
    losses = []
    for pixels, y, _, _ in tqdm(loader, desc="train", leave=False):
        pixels = pixels.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(pixels)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.patch_head.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, loader, device, use_amp: bool) -> pd.DataFrame:
    model.eval()
    rows = []
    for pixels, y, exam_id, patient_id in tqdm(loader, desc="predict", leave=False):
        pixels = pixels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            score = torch.sigmoid(model(pixels)).float().cpu().numpy()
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


def build_model(args) -> PulsePatchPrognosisModel:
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
    head = BinaryPatchHead(base, hidden_dim=args.mlp_hidden, dropout=args.dropout)
    return PulsePatchPrognosisModel(args.pulse_path, head)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CODE-15% ECG prognosis with streamed PULSE patch tokens.")
    parser.add_argument("--manifest", type=Path, default=EXT / "code15_images_lowq_5y_mortality" / "manifest.csv")
    parser.add_argument("--label-col", default="death_5y")
    parser.add_argument("--eligible-col", default="death_5y_eligible")
    parser.add_argument("--tag", default="code15_patch_cnn2_c256_lr1e4_pos20_lowq_5y_mortality")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pulse-path", type=Path, default=PULSE_PATH)
    parser.add_argument("--head-type", choices=["attention", "cnn", "multiscale", "transformer", "lead"], default="cnn")
    parser.add_argument("--cnn-channels", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=2)
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--n-queries", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--no-cls", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=5e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-pos-frac", type=float, default=0.20)
    parser.add_argument("--selection-metric", choices=["auroc", "auprc"], default="auroc")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-val-rows", type=int, default=0)
    parser.add_argument("--max-test-rows", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Load best.pt and write metrics/predictions without training.")
    parser.add_argument("--eval-splits", nargs="+", choices=["train", "val", "test"], default=["train", "val", "test"])
    parser.add_argument("--init-checkpoint-dir", type=Path, default=None, help="Optional checkpoint dir whose best.pt patch_head initializes this run.")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    df = pd.read_csv(args.manifest, low_memory=False)
    df = resolve_images(df, ROOT)
    if args.eligible_col:
        eligible = pd.to_numeric(df[args.eligible_col], errors="coerce").fillna(0).astype(int) == 1
        df = df[eligible].copy()
    df[args.label_col] = pd.to_numeric(df[args.label_col], errors="coerce").fillna(0).astype(int)
    df["is_positive_task_sample"] = df[args.label_col].astype(bool)

    missing = ~df["image_abs"].map(lambda x: Path(x).exists())
    if missing.any():
        examples = df.loc[missing, "image_abs"].head(3).tolist()
        raise FileNotFoundError(f"Missing image files: {int(missing.sum())}; examples={examples}")

    print(f"[code15-patch] device={device} manifest={args.manifest}")
    print(f"[code15-patch] strategy=head={args.head_type} conv_layers={args.conv_layers} c={args.cnn_channels} lr={args.learning_rate} pos_frac={args.train_pos_frac} cls={not args.no_cls}")
    print(f"[code15-patch] rows={len(df)} exams={df['exam_id'].nunique()} patients={df['patient_id'].nunique()}")
    print(f"[code15-patch] images_by_split={df['split'].value_counts().to_dict()}")
    print(f"[code15-patch] positives_by_split={df.groupby('split')[args.label_col].sum().to_dict()}")
    if args.dry_run:
        return

    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)
    loaders, frames = make_loaders(df, processor, args, device)
    for split, frame in frames.items():
        print(f"[code15-patch] {split}: rows={len(frame)} exams={frame['exam_id'].nunique()} positives={int(frame[args.label_col].sum())}")

    out_dir = ROOT / "modeling" / "outputs" / "code15" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.csv"
    best_path = out_dir / "best.pt"
    save_json(out_dir / "config.json", jsonable_args(args))

    model = build_model(args).to(device)
    use_amp = bool(args.amp and device.type == "cuda")

    if args.init_checkpoint_dir is not None and not args.eval_only:
        init_path = args.init_checkpoint_dir / "best.pt"
        init_ckpt = torch.load(init_path, map_location=device)
        model.patch_head.load_state_dict(init_ckpt["patch_head"])
        print(f"[code15-patch] initialized patch_head from {init_path} epoch={init_ckpt.get('epoch')}")

    if args.eval_only:
        ckpt = torch.load(best_path, map_location=device)
        model.patch_head.load_state_dict(ckpt["patch_head"])
        print(f"[code15-patch] eval-only loaded best epoch {ckpt['epoch']}")
        all_metrics = {}
        all_preds = []
        for split in args.eval_splits:
            pred_img = predict(model, loaders[split], device, use_amp)
            metrics, pred_exam = aggregate_and_score(pred_img)
            pred_exam["split"] = split
            all_metrics[split] = metrics
            all_preds.append(pred_exam)
        suffix = "_".join(args.eval_splits)
        save_json(out_dir / f"metrics_eval_{suffix}.json", all_metrics)
        pd.concat(all_preds, ignore_index=True).to_csv(out_dir / f"predictions_eval_{suffix}.csv", index=False)
        print(json.dumps(all_metrics, indent=2))
        print(f"[code15-patch] eval-only saved {out_dir}")
        return

    optimizer = torch.optim.AdamW(model.patch_head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.train_pos_frac > 0:
        pos_weight = torch.tensor(1.0, device=device)
        print(f"[code15-patch] sampler target_pos_frac={args.train_pos_frac}; pos_weight=1")
    else:
        y_train = frames["train"][args.label_col].astype(int)
        n_pos = int(y_train.sum())
        n_neg = int((y_train == 0).sum())
        pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32)
        print(f"[code15-patch] no sampler; pos_weight={float(pos_weight):.3f}")

    best_score = -float("inf")
    bad = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, scaler, device, pos_weight, use_amp)
        val_pred_img = predict(model, loaders["val"], device, use_amp)
        val_metrics, _ = aggregate_and_score(val_pred_img)
        row = {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        append_csv(history_path, row)
        score = val_metrics[args.selection_metric]
        improved = np.isfinite(score) and score > best_score + args.min_delta
        if improved:
            best_score = score
            bad = 0
            torch.save(
                {
                    "epoch": epoch,
                    "patch_head": model.patch_head.state_dict(),
                    "args": jsonable_args(args),
                    "val_metrics": val_metrics,
                },
                best_path,
            )
        else:
            bad += 1
        print(
            f"[code15-patch] epoch={epoch} loss={loss:.4f} "
            f"val_auroc={val_metrics['auroc']:.4f} val_auprc={val_metrics['auprc']:.4f} "
            f"select={args.selection_metric}:{score:.4f} best={best_score:.4f} bad={bad}/{args.patience}",
            flush=True,
        )
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device)
    model.patch_head.load_state_dict(ckpt["patch_head"])
    print(f"[code15-patch] loaded best epoch {ckpt['epoch']}")

    all_metrics = {}
    all_preds = []
    for split in ["train", "val", "test"]:
        pred_img = predict(model, loaders[split], device, use_amp)
        metrics, pred_exam = aggregate_and_score(pred_img)
        pred_exam["split"] = split
        all_metrics[split] = metrics
        all_preds.append(pred_exam)

    save_json(out_dir / "metrics.json", all_metrics)
    pd.concat(all_preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[code15-patch] saved {out_dir}")


if __name__ == "__main__":
    main()
