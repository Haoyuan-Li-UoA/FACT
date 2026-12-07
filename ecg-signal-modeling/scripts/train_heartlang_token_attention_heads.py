#!/usr/bin/env python3
"""Train token-level attention heads on frozen HeartLang QRS-token sequences."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from timm import create_model
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
HEARTLANG_ROOT = ROOT / "HeartLang"
sys.path.insert(0, str(HEARTLANG_ROOT))

import modeling_finetune  # noqa: F401,E402 - registers HeartLang_finetune_base


TASKS = {
    "primary4": {
        "split_col": "split",
        "labels": ["AF", "IHD", "AF_5y", "IHD_5y"],
        "masks": [None, None, "eligible_AF_5y", "eligible_IHD_5y"],
        "names": ["AF_prevalent", "IHD_prevalent", "AF_5y_incident", "IHD_5y_incident"],
    },
    "af_hf": {
        "split_col": "af_hf_split",
        "labels": ["AF_HF_5y"],
        "masks": ["eligible_AF_HF_5y"],
        "names": ["AF_HF_5y"],
    },
    "ihd_death": {
        "split_col": "ihd_death_split",
        "labels": ["IHD_death_5y"],
        "masks": ["eligible_IHD_death_5y"],
        "names": ["IHD_death_5y"],
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--qrs-dir", default="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks")
    p.add_argument("--checkpoint", default="HeartLang/checkpoints/heartlang_base/checkpoint-200.pth")
    p.add_argument("--task", choices=sorted(TASKS), default="primary4")
    p.add_argument("--out-tag", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--select-metric", choices=["auroc", "auprc"], default="auroc")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="Optional manifest-row limit for smoke tests.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_backbone_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> Tuple[int, int, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model_state = model.state_dict()
    converted: Dict[str, torch.Tensor] = {}
    skipped = 0
    for key, value in state.items():
        for candidate in (key, f"backbone.{key}"):
            if candidate in model_state and model_state[candidate].shape == value.shape:
                converted[candidate] = value
                break
        else:
            skipped += 1
    missing, unexpected = model.load_state_dict(converted, strict=False)
    return len(converted), len(missing), skipped + len(unexpected)


def safe_auc(y, p, kind="roc") -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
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


class HeartLangQRSDataset(Dataset):
    def __init__(self, df: pd.DataFrame, qrs_dir: Path, spec: dict):
        self.df = df.reset_index(drop=True)
        self.data = np.load(qrs_dir / "qrs_data.npy", mmap_mode="r")
        self.in_chans = np.load(qrs_dir / "qrs_in_chans.npy", mmap_mode="r")
        self.in_times = np.load(qrs_dir / "qrs_in_times.npy", mmap_mode="r")
        labels = []
        masks = []
        for label_col, mask_col in zip(spec["labels"], spec["masks"]):
            labels.append(pd.to_numeric(self.df[label_col], errors="coerce").fillna(0).to_numpy(np.float32))
            if mask_col is None:
                masks.append(np.ones(len(self.df), dtype=np.float32))
            else:
                masks.append(pd.to_numeric(self.df[mask_col], errors="coerce").fillna(0).to_numpy(np.float32))
        self.y = np.stack(labels, axis=1)
        self.m = np.stack(masks, axis=1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        qidx = int(row["qrs_index"])
        qrs = np.array(self.data[qidx], copy=True)
        in_chans = np.array(self.in_chans[qidx], copy=True)
        valid = ((in_chans > 0) & (np.abs(qrs).sum(axis=1) > 0)).astype(np.bool_)
        return (
            torch.as_tensor(qrs, dtype=torch.float32),
            torch.as_tensor(in_chans, dtype=torch.long),
            torch.as_tensor(np.array(self.in_times[qidx], copy=True), dtype=torch.long),
            torch.as_tensor(valid, dtype=torch.bool),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(self.m[idx], dtype=torch.float32),
            int(row["eid"]),
        )


class LabelAttentionHead(nn.Module):
    def __init__(self, dim: int, n_out: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, n_out)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(n_out, dim))
        self.bias = nn.Parameter(torch.zeros(n_out))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.norm(tokens))
        scores = self.score(x).transpose(1, 2)
        scores = scores.masked_fill(~token_mask[:, None, :], torch.finfo(scores.dtype).min)
        attn = scores.softmax(dim=-1)
        ctx = torch.einsum("blt,btd->bld", attn, x)
        return (ctx * self.weight[None, :, :]).sum(dim=-1) + self.bias[None, :]


class FrozenHeartLangAttention(nn.Module):
    def __init__(self, backbone: nn.Module, n_out: int, dropout: float):
        super().__init__()
        self.backbone = backbone
        self.head = LabelAttentionHead(768, n_out, dropout)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def forward(self, qrs, in_chans, in_times, qrs_valid):
        with torch.no_grad():
            tokens = self.backbone(qrs, in_chan_matrix=in_chans, in_time_matrix=in_times, return_all_tokens=True)
        cls_valid = torch.ones((qrs_valid.shape[0], 1), dtype=torch.bool, device=qrs_valid.device)
        token_mask = torch.cat([cls_valid, qrs_valid], dim=1)
        return self.head(tokens, token_mask)


def make_loader(ds: HeartLangQRSDataset, batch_size: int, train: bool, pos_frac: float, num_workers: int):
    if not train:
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    any_pos = ((ds.y == 1) & (ds.m == 1)).any(axis=1)
    n_pos = int(any_pos.sum())
    n_neg = len(any_pos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    w_pos = float(pos_frac / (1.0 - pos_frac)) * float(n_neg / n_pos)
    weights = np.where(any_pos, w_pos, 1.0).astype(np.float32)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)


def masked_loss(logits, y, m, pos_weight):
    raw = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight.to(y.device))
    return (raw * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    eids, ys, ms, ps = [], [], [], []
    for qrs, in_chans, in_times, valid, y, m, batch_eids in tqdm(loader, desc="predict", leave=False):
        logits = model(qrs.to(device), in_chans.to(device), in_times.to(device), valid.to(device))
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
        ms.append(m.numpy())
        eids.extend(batch_eids.tolist())
    return np.asarray(eids), np.concatenate(ys), np.concatenate(ms), np.concatenate(ps)


def metrics_for(names, y, m, p, prefix):
    out = {}
    for j, name in enumerate(names):
        sel = m[:, j].astype(bool)
        out[f"{prefix}_{name}_n"] = int(sel.sum())
        out[f"{prefix}_{name}_pos"] = int(y[sel, j].sum()) if sel.any() else 0
        out[f"{prefix}_{name}_auroc"] = safe_auc(y[sel, j], p[sel, j], "roc") if sel.any() else float("nan")
        out[f"{prefix}_{name}_auprc"] = safe_auc(y[sel, j], p[sel, j], "pr") if sel.any() else float("nan")
    roc_vals = [v for k, v in out.items() if k.endswith("_auroc") and np.isfinite(v)]
    pr_vals = [v for k, v in out.items() if k.endswith("_auprc") and np.isfinite(v)]
    out[f"{prefix}_mean_auroc"] = float(np.mean(roc_vals)) if roc_vals else float("nan")
    out[f"{prefix}_mean_auprc"] = float(np.mean(pr_vals)) if pr_vals else float("nan")
    return out


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_arg(args.device)
    spec = TASKS[args.task]
    names = spec["names"]

    manifest = pd.read_csv(ROOT / args.manifest)
    qrs_dir = ROOT / args.qrs_dir
    qrs_eids = np.load(qrs_dir / "eids.npy", mmap_mode="r").astype(int)
    qrs_manifest_index = np.load(qrs_dir / "manifest_index.npy", mmap_mode="r").astype(int)
    qrs_index = pd.DataFrame({"manifest_index": qrs_manifest_index, "eid": qrs_eids, "qrs_index": np.arange(len(qrs_eids))})
    manifest = manifest.reset_index(names="manifest_index")
    df = manifest.merge(qrs_index, on=["manifest_index", "eid"], how="inner")
    df = df[df[spec["split_col"]].isin(["train", "val", "test"])].copy()
    if args.limit:
        df = df.groupby(spec["split_col"], group_keys=False).head(args.limit).copy()

    train_df = df[df[spec["split_col"]] == "train"].copy()
    val_df = df[df[spec["split_col"]] == "val"].copy()
    test_df = df[df[spec["split_col"]] == "test"].copy()
    train_ds = HeartLangQRSDataset(train_df, qrs_dir, spec)
    val_ds = HeartLangQRSDataset(val_df, qrs_dir, spec)
    test_ds = HeartLangQRSDataset(test_df, qrs_dir, spec)
    train_loader = make_loader(train_ds, args.batch_size, True, args.pos_frac, args.num_workers)
    train_eval_loader = make_loader(train_ds, args.batch_size, False, args.pos_frac, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.pos_frac, args.num_workers)
    test_loader = make_loader(test_ds, args.batch_size, False, args.pos_frac, args.num_workers)

    pos = train_ds.y * train_ds.m
    neg = (1 - train_ds.y) * train_ds.m
    pos_weight = torch.as_tensor(np.clip(neg.sum(0) / np.maximum(pos.sum(0), 1.0), 1.0, 100.0), dtype=torch.float32)

    backbone_model = create_model("HeartLang_finetune_base", num_classes=1)
    loaded, missing, skipped = load_backbone_checkpoint(backbone_model, ROOT / args.checkpoint)
    model = FrozenHeartLangAttention(backbone_model.backbone, len(names), args.dropout).to(device)
    opt = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    tag = args.out_tag or f"heartlang_token_attention_{args.task}"
    out_dir = ROOT / "ecg-signal-modeling" / "outputs" / "models" / tag
    pred_dir = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
    metric_dir = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.csv"
    best_path = out_dir / "best.pt"

    best_val = -np.inf
    bad = 0
    select_key = f"val_mean_{args.select_metric}"
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.backbone.eval()
        losses = []
        for qrs, in_chans, in_times, valid, y, m, _ in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            opt.zero_grad(set_to_none=True)
            logits = model(qrs.to(device), in_chans.to(device), in_times.to(device), valid.to(device))
            loss = masked_loss(logits, y.to(device), m.to(device), pos_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        _, vy, vm, vp = predict(model, val_loader, device)
        val_metrics = metrics_for(names, vy, vm, vp, "val")
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metrics}
        append_csv(history_path, row)
        score = float(val_metrics[select_key])
        if (not best_path.exists()) or (np.isfinite(score) and score > best_val):
            best_val = score if np.isfinite(score) else best_val
            bad = 0
            torch.save({"head": model.head.state_dict(), "args": vars(args), "val_metrics": val_metrics}, best_path)
        else:
            bad += 1
        if bad >= args.patience:
            break

    state = torch.load(best_path, map_location=device, weights_only=False)
    model.head.load_state_dict(state["head"])
    final_metrics = {
        "task": args.task,
        "arch": "heartlang_frozen_token_attention",
        "backbone_checkpoint": str(ROOT / args.checkpoint),
        "loaded_tensors": int(loaded),
        "missing_after_partial_load": int(missing),
        "skipped_or_unexpected_tensors": int(skipped),
        "feature_dim": 768,
        "best_val_metric": select_key,
        "best_val_score": float(best_val),
    }
    rows = []
    for split_name, loader in [("train", train_eval_loader), ("val", val_loader), ("test", test_loader)]:
        eids, y, m, p = predict(model, loader, device)
        final_metrics.update(metrics_for(names, y, m, p, split_name))
        for i, eid in enumerate(eids):
            row = {"eid": int(eid), "split": split_name}
            for j, name in enumerate(names):
                row[f"{name}_label"] = int(y[i, j])
                row[f"{name}_eligible"] = int(m[i, j])
                row[f"{name}_score"] = float(p[i, j])
            rows.append(row)

    pd.DataFrame(rows).to_csv(pred_dir / f"{tag}_predictions.csv", index=False)
    (metric_dir / f"{tag}_metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()
