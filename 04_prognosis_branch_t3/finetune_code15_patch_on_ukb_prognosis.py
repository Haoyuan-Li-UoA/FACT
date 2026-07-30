#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-ECG" prognosis branch, STAGE 2 of the
#                 two-stage sequential transfer described there ("fine-tuned
#                 on CODE-15% ... yielding h_i^{ecg,prog}"): loads the stage-1
#                 CODE-15% checkpoint from train_code15_image_patch_prognosis.py
#                 and continues training only on the UKB post-IHD prognosis
#                 cohort (T3), never mixing CODE-15% and UKB in one batch.
# Produces      : the frozen ECG-only checkpoint for UKB T3 (Table 1 FACT-ECG
#                 row, AUROC 0.757). The AF-T3 ECG column of Table 3
#                 ("Generality beyond IHD") is described as reusing this
#                 branch's frozen representation; the exact script invocation
#                 that produced the AF-T3 ECG checkpoint specifically was not
#                 independently re-verified for this code appendix -- see the
#                 reproducibility-checklist supplementary material, Appendix
#                 A.7, for what was and was not confirmed for AF-T3.
# Checklist ref : 4.13 (UKB fine-tune stage: epochs<=20 (best=18), lr=2e-5,
#                 weight_decay=5e-3, dropout=0.30, batch_size=512, positive-
#                 resampling target=0.25, checkpoint selection=val AUROC).
# =============================================================================
"""Fine-tune a CODE-trained ECG patch head on UKB prognosis labels.

The original CODE checkpoint is treated as read-only. This script loads only
the saved patch head, fine-tunes on cached UKB PULSE patch embeddings, and
writes a new checkpoint/metrics directory.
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
from modeling.scripts.train_code15_image_patch_prognosis import BinaryPatchHead  # noqa: E402


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_metric(y, score, kind: str = "roc") -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    if kind == "pr":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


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


def load_task_frame(
    feature_dir: Path,
    labels_path: Path,
    task: str,
    horizon: int,
    label_col_override: str | None = None,
    eligible_col_override: str | None = None,
    cohort_col_override: str | None = None,
    split_override: Path | None = None,
    split_override_col: str = "ihd_prognosis_split",
) -> pd.DataFrame:
    meta = pd.read_csv(feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    labels = pd.read_csv(labels_path, low_memory=False)
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce")
    labels["eid"] = pd.to_numeric(labels["eid"], errors="coerce")
    task = task.upper()
    cohort_col = cohort_col_override or f"{task}_ecg_prognosis_cohort"
    label_col = label_col_override or f"{task}_ecg_prog_death_{horizon}y"
    eligible_col = eligible_col_override or f"{label_col}_eligible"
    keep = ["eid", cohort_col, label_col, eligible_col]
    df = meta.merge(labels[keep], on="eid", how="inner")
    cohort = pd.to_numeric(df[cohort_col], errors="coerce").fillna(0).astype(int) == 1
    eligible = pd.to_numeric(df[eligible_col], errors="coerce").fillna(0).astype(int) == 1
    df = df[cohort & eligible].copy()
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int)
    if split_override is not None:
        override = pd.read_csv(split_override, usecols=["eid", split_override_col], low_memory=False)
        override["eid"] = pd.to_numeric(override["eid"], errors="coerce")
        df = df.merge(override[["eid", split_override_col]], on="eid", how="inner")
        df["split"] = df[split_override_col]
        df = df.drop(columns=[split_override_col])
        print(f"[load_task_frame] split overridden from {split_override} (col={split_override_col})")
    if "split" not in df.columns:
        raise ValueError(f"{feature_dir / 'metadata.csv'} must include a split column")
    return df.reset_index(drop=True)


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


def make_sampler(frame: pd.DataFrame, label_col: str, target_pos_frac: float) -> WeightedRandomSampler | None:
    y = pd.to_numeric(frame[label_col], errors="coerce").fillna(0).astype(int).to_numpy()
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(y == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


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


def make_loader(frame, cls, patches, label_col, batch_size, num_workers, device, sampler=None, shuffle=False):
    ds = UKBPatchDataset(frame, cls, patches, label_col)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def aggregate_and_score(pred: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = pred.groupby("eid", as_index=False).agg(label=("label", "max"), score=("score", "mean"), image_rows=("score", "size"))
    y = agg["label"].to_numpy(int)
    s = agg["score"].to_numpy(float)
    metrics = {
        "auroc": safe_metric(y, s, "roc"),
        "auprc": safe_metric(y, s, "pr"),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "n_eids": int(len(agg)),
        "positives": int(np.sum(y)) if len(y) else 0,
        "image_rows": int(len(pred)),
    }
    return metrics, agg


@torch.no_grad()
def predict(head: BinaryPatchHead, loader: DataLoader, device: torch.device, use_amp: bool) -> pd.DataFrame:
    head.eval()
    rows = []
    for cls, patches, y, eids in tqdm(loader, desc="predict", leave=False):
        cls = cls.to(device, non_blocking=True)
        patches = patches.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            score = torch.sigmoid(head(cls, patches)).float().cpu().numpy()
        for eid, yy, ss in zip(eids.tolist(), y.numpy(), score):
            rows.append({"eid": int(eid), "label": int(yy), "score": float(ss)})
    return pd.DataFrame(rows)


def train_epoch(head, loader, optimizer, scaler, device, pos_weight, use_amp) -> float:
    head.train()
    losses = []
    for cls, patches, y, _ in tqdm(loader, desc="train", leave=False):
        cls = cls.to(device, non_blocking=True)
        patches = patches.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = nn.functional.binary_cross_entropy_with_logits(head(cls, patches), y, pos_weight=pos_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune CODE patch prognosis head on UKB prognosis labels.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--task", choices=["AF", "IHD", "af", "ihd"], required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "modeling/outputs/features/pulse_patch_lowq")
    parser.add_argument("--labels", type=Path, default=ROOT / "ukb_all/ecg_af_ihd_prognosis_labels.csv")
    parser.add_argument("--out-root", type=Path, default=ROOT / "modeling/outputs/code15_ukb_finetune")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--label-col", default=None)
    parser.add_argument("--eligible-col", default=None)
    parser.add_argument("--cohort-col", default=None)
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
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-pos-frac", type=float, default=0.30)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--selection-metric", choices=["auprc", "auroc"], default="auprc")
    parser.add_argument("--split-override", type=Path, default=None,
                        help="CSV with [eid, split_col] to override metadata.csv split (e.g. stratified IHD split)")
    parser.add_argument("--split-override-col", default="ihd_prognosis_split")
    args = parser.parse_args()

    seed_everything(args.seed)
    task = args.task.upper()
    label_col = args.label_col or f"{task}_ecg_prog_death_{args.horizon}y"
    device = get_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    df = load_task_frame(
        args.feature_dir,
        args.labels,
        task,
        args.horizon,
        label_col_override=args.label_col,
        eligible_col_override=args.eligible_col,
        cohort_col_override=args.cohort_col,
        split_override=args.split_override,
        split_override_col=args.split_override_col,
    )
    cls = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches = np.load(args.feature_dir / "patches.npy", mmap_mode="r")

    out_dir = args.out_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config.json", jsonable_args(args))

    head = build_head(args).to(device)
    ckpt = torch.load(args.checkpoint_dir / "best.pt", map_location=device)
    head.load_state_dict(ckpt["patch_head"])
    print(f"[ukb-ft:{task}] loaded CODE checkpoint epoch={ckpt.get('epoch')} from {args.checkpoint_dir}")

    frames = {split: df[df["split"] == split].copy().reset_index(drop=True) for split in ["train", "val", "test"]}
    for split, frame in frames.items():
        eid_frame = frame.drop_duplicates("eid")
        print(
            f"[ukb-ft:{task}] {split}: rows={len(frame)} eids={eid_frame['eid'].nunique()} "
            f"positives={int(eid_frame[label_col].sum())}"
        )

    sampler = make_sampler(frames["train"], label_col, args.train_pos_frac)
    if sampler is not None:
        pos_weight = torch.tensor(1.0, device=device)
        print(f"[ukb-ft:{task}] sampler target_pos_frac={args.train_pos_frac}; pos_weight=1")
    else:
        y_train = frames["train"].drop_duplicates("eid")[label_col].astype(int)
        n_pos = int(y_train.sum())
        n_neg = int((y_train == 0).sum())
        pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32)
        print(f"[ukb-ft:{task}] no sampler; pos_weight={float(pos_weight):.3f}")

    loaders = {
        "train": make_loader(frames["train"], cls, patches, label_col, args.batch_size, args.num_workers, device, sampler=sampler),
        "val": make_loader(frames["val"], cls, patches, label_col, args.batch_size, args.num_workers, device),
        "test": make_loader(frames["test"], cls, patches, label_col, args.batch_size, args.num_workers, device),
    }

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history_path = out_dir / "history.csv"
    best_path = out_dir / "best.pt"
    best_score = -float("inf")
    bad = 0

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(head, loaders["train"], optimizer, scaler, device, pos_weight, use_amp)
        val_pred = predict(head, loaders["val"], device, use_amp)
        val_metrics, _ = aggregate_and_score(val_pred)
        score = val_metrics[args.selection_metric]
        row = {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        append_csv(history_path, row)
        improved = np.isfinite(score) and score > best_score + args.min_delta
        if improved:
            best_score = score
            bad = 0
            torch.save(
                {
                    "epoch": epoch,
                    "patch_head": head.state_dict(),
                    "args": jsonable_args(args),
                    "source_checkpoint": str(args.checkpoint_dir),
                    "val_metrics": val_metrics,
                },
                best_path,
            )
        else:
            bad += 1
        print(
            f"[ukb-ft:{task}] epoch={epoch} loss={loss:.4f} val_auroc={val_metrics['auroc']:.4f} "
            f"val_auprc={val_metrics['auprc']:.4f} best_{args.selection_metric}={best_score:.4f} bad={bad}/{args.patience}",
            flush=True,
        )
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device)
    head.load_state_dict(ckpt["patch_head"])
    print(f"[ukb-ft:{task}] loaded best epoch={ckpt.get('epoch')}")

    metrics = {}
    preds = []
    for split in ["train", "val", "test"]:
        pred_img = predict(head, loaders[split], device, use_amp)
        split_metrics, pred_eid = aggregate_and_score(pred_img)
        pred_eid["split"] = split
        pred_eid["task"] = task
        metrics[split] = split_metrics
        preds.append(pred_eid)

    save_json(out_dir / "metrics.json", metrics)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"[ukb-ft:{task}] saved {out_dir}")


if __name__ == "__main__":
    main()
