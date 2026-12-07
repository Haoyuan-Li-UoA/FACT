#!/usr/bin/env python3
"""Domain-adaptive continued pretraining for HeartLang with a fixed VQ-HBR codebook.

This keeps the VQ-HBR tokenizer frozen and optimizes the HeartLang masked ECG
sentence objective on local QRS-token caches. By default, when a UKB manifest is
provided, only the train split is used for optimization and val is used for
monitoring, keeping the downstream test split untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from timm import create_model
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
HEARTLANG_ROOT = ROOT / "HeartLang"
sys.path.insert(0, str(HEARTLANG_ROOT))

import modeling_pretrain  # noqa: F401,E402 - registers HeartLang
import modeling_vqhbr  # noqa: F401,E402 - registers vqhbr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--qrs-dir",
        action="append",
        required=True,
        help="Split-filtered QRS cache directory. Can be supplied multiple times.",
    )
    p.add_argument(
        "--unsplit-train-qrs-dir",
        action="append",
        default=[],
        help="QRS cache directory to add to training without manifest split filtering, e.g. unlabeled CODE-15.",
    )
    p.add_argument(
        "--manifest",
        default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv",
        help="Optional UKB task manifest for split filtering. Use '' to disable.",
    )
    p.add_argument("--split-col", default="split")
    p.add_argument("--train-splits", nargs="+", default=["train"])
    p.add_argument("--val-splits", nargs="+", default=["val"])
    p.add_argument("--init-checkpoint", default="", help="Path to init checkpoint. Empty string = train from random init (from scratch).")
    p.add_argument("--tokenizer-checkpoint", default="HeartLang/checkpoints/vqhbr/MIMIC-IV/checkpoint-100.pth")
    p.add_argument("--output-dir", default="ecg-signal-modeling/outputs/models/heartlang_contpretrain_ukb")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--warmup-epochs", type=int, default=0, help="Linear LR warmup epochs. 0 = no warmup (fine-tuning default). Set >0 for from-scratch.")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mask-ratio", type=float, default=0.50)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--clip-grad", type=float, default=3.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def random_masking(x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
    batch, seq_len, _ = x.shape
    len_keep = int(seq_len * (1.0 - mask_ratio))
    noise = torch.rand(batch, seq_len, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    mask = torch.ones(batch, seq_len, device=x.device)
    mask[:, :len_keep] = 0
    return torch.gather(mask, dim=1, index=ids_restore).to(torch.bool)


def load_heartlang_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> Tuple[int, int, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model_state = model.state_dict()
    converted: Dict[str, torch.Tensor] = {}
    skipped = 0
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            converted[key] = value
        else:
            skipped += 1
    missing, unexpected = model.load_state_dict(converted, strict=False)
    return len(converted), len(missing), skipped + len(unexpected)


def load_tokenizer(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    tokenizer = create_model(
        "vqhbr",
        pretrained=True,
        pretrained_weight=str(checkpoint_path),
        as_tokenzer=True,
        n_code=8192,
        code_dim=128,
    )
    tokenizer.to(device)
    tokenizer.eval()
    for p in tokenizer.parameters():
        p.requires_grad_(False)
    return tokenizer


class QRSMemmapDataset(Dataset):
    def __init__(self, qrs_dir: Path):
        self.qrs_dir = qrs_dir
        self.data = np.load(qrs_dir / "qrs_data.npy", mmap_mode="r")
        self.in_chans = np.load(qrs_dir / "qrs_in_chans.npy", mmap_mode="r")
        self.in_times = np.load(qrs_dir / "qrs_in_times.npy", mmap_mode="r")
        self.eids = np.load(qrs_dir / "eids.npy", mmap_mode="r")
        self.manifest_index = np.load(qrs_dir / "manifest_index.npy", mmap_mode="r")

    def __len__(self) -> int:
        return int(len(self.eids))

    def __getitem__(self, idx: int):
        return (
            torch.as_tensor(np.array(self.data[idx], copy=True), dtype=torch.float32),
            torch.as_tensor(np.array(self.in_chans[idx], copy=True), dtype=torch.long),
            torch.as_tensor(np.array(self.in_times[idx], copy=True), dtype=torch.long),
            int(self.eids[idx]),
            int(self.manifest_index[idx]),
        )


def split_indices_for_dataset(
    ds: QRSMemmapDataset,
    manifest: pd.DataFrame | None,
    split_col: str,
    split_values: Sequence[str],
) -> np.ndarray:
    if manifest is None:
        return np.arange(len(ds), dtype=np.int64)
    split_values = set(split_values)
    split_series = manifest.iloc[np.asarray(ds.manifest_index, dtype=np.int64)][split_col].astype(str).to_numpy()
    return np.flatnonzero(np.isin(split_series, list(split_values))).astype(np.int64)


def build_split_dataset(
    qrs_dirs: Iterable[Path],
    manifest: pd.DataFrame | None,
    split_col: str,
    split_values: Sequence[str],
    limit: int,
) -> Dataset:
    parts = []
    for qrs_dir in qrs_dirs:
        ds = QRSMemmapDataset(qrs_dir)
        idx = split_indices_for_dataset(ds, manifest, split_col, split_values)
        if limit and len(idx) > limit:
            rng = np.random.default_rng(42)
            idx = np.sort(rng.choice(idx, size=limit, replace=False))
        parts.append(Subset(ds, idx.tolist()))
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


def concat_datasets(parts: Sequence[Dataset]) -> Dataset:
    if not parts:
        raise ValueError("at least one dataset is required")
    return parts[0] if len(parts) == 1 else ConcatDataset(list(parts))


def cosine_lr(base_lr: float, min_lr: float, epoch: int, epochs: int, warmup_epochs: int = 0) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return base_lr * epoch / warmup_epochs
    effective_epoch = epoch - warmup_epochs
    effective_epochs = max(epochs - warmup_epochs, 1)
    if effective_epochs <= 1:
        return base_lr
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * (effective_epoch - 1) / (effective_epochs - 1)))


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def step_batch(
    model: torch.nn.Module,
    tokenizer: torch.nn.Module,
    batch,
    device: torch.device,
    mask_ratio: float,
    loss_fn: nn.Module,
    train: bool,
) -> tuple[torch.Tensor, float]:
    samples, in_chans, in_times = batch[:3]
    samples = samples.to(device, non_blocking=True)
    in_chans = in_chans.to(device, non_blocking=True)
    in_times = in_times.to(device, non_blocking=True)
    mask = random_masking(samples, mask_ratio)

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        input_ids = tokenizer.get_codebook_indices(samples, in_chan_matrix=in_chans, in_time_matrix=in_times)
        labels = input_ids[mask]

    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        logits = model(
            samples,
            mask_bool_matrix=mask,
            in_chan_matrix=in_chans,
            in_time_matrix=in_times,
            return_qrs_tokens=False,
            return_all_tokens=False,
        )
        loss = loss_fn(logits, labels)
    acc = (logits.argmax(dim=-1) == labels).float().mean().item()
    return loss, acc


def run_epoch(
    model: torch.nn.Module,
    tokenizer: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mask_ratio: float,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler | None,
    grad_accum: int,
    clip_grad: float,
) -> dict:
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    accs = []
    if train:
        optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(tqdm(loader, desc="train" if train else "val", leave=False), start=1):
        loss, acc = step_batch(model, tokenizer, batch, device, mask_ratio, loss_fn, train)
        losses.append(float(loss.detach().cpu()))
        accs.append(float(acc))
        if train:
            scaled = loss / grad_accum
            assert scaler is not None
            scaler.scale(scaled).backward()
            if step % grad_accum == 0 or step == len(loader):
                if clip_grad > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
    return {"loss": float(np.mean(losses)), "mlm_acc": float(np.mean(accs))}


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_arg(args.device)
    qrs_dirs = [ROOT / p for p in args.qrs_dir]
    unsplit_train_qrs_dirs = [ROOT / p for p in args.unsplit_train_qrs_dir]
    manifest = pd.read_csv(ROOT / args.manifest) if args.manifest else None
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_parts: list[Dataset] = [
        build_split_dataset(qrs_dirs, manifest, args.split_col, args.train_splits, args.limit_train)
    ]
    for qrs_dir in unsplit_train_qrs_dirs:
        ds = QRSMemmapDataset(qrs_dir)
        if args.limit_train and len(ds) > args.limit_train:
            rng = np.random.default_rng(args.seed)
            idx = np.sort(rng.choice(np.arange(len(ds), dtype=np.int64), size=args.limit_train, replace=False))
            ds = Subset(ds, idx.tolist())
        train_parts.append(ds)
    train_ds = concat_datasets(train_parts)
    val_ds = build_split_dataset(qrs_dirs, manifest, args.split_col, args.val_splits, args.limit_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=False)

    model = create_model("HeartLang", pretrained=False, vocab_size=8192)
    loaded = missing = skipped = 0
    if args.init_checkpoint:
        loaded, missing, skipped = load_heartlang_checkpoint(model, ROOT / args.init_checkpoint)
        print(f"Checkpoint loaded: {loaded} tensors matched, {missing} missing, {skipped} skipped/unexpected")
    else:
        print("No init checkpoint — training from random initialization")
    model.to(device)
    tokenizer = load_tokenizer(ROOT / args.tokenizer_checkpoint, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98), eps=1e-8)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    config = vars(args) | {
        "device_resolved": str(device),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "split_filtered_qrs_dirs": [str(p) for p in qrs_dirs],
        "unsplit_train_qrs_dirs": [str(p) for p in unsplit_train_qrs_dirs],
        "loaded_tensors": loaded,
        "missing_after_load": missing,
        "skipped_or_unexpected": skipped,
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        lr = cosine_lr(args.lr, args.min_lr, epoch, args.epochs, args.warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_stats = run_epoch(model, tokenizer, train_loader, device, args.mask_ratio, optimizer, scaler, args.grad_accum, args.clip_grad)
        row = {"epoch": epoch, "lr": lr, **{f"train_{k}": v for k, v in train_stats.items()}}
        if args.eval_every and epoch % args.eval_every == 0:
            with torch.inference_mode():
                val_stats = run_epoch(model, tokenizer, val_loader, device, args.mask_ratio, None, None, 1, 0.0)
            row.update({f"val_{k}": v for k, v in val_stats.items()})
            if val_stats["loss"] < best_val:
                best_val = val_stats["loss"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args), "val_stats": val_stats}, out_dir / "best.pt")
        append_csv(out_dir / "history.csv", row)
        if args.save_every and epoch % args.save_every == 0:
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, out_dir / f"checkpoint-{epoch}.pt")
        print(json.dumps(row), flush=True)

    torch.save({"model": model.state_dict(), "epoch": args.epochs, "args": vars(args)}, out_dir / "last.pt")


if __name__ == "__main__":
    main()
