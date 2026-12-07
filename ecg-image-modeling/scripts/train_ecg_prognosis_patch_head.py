#!/usr/bin/env python3
"""Train ECG-only prognosis heads on cached PULSE patch embeddings."""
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

from modeling.ecdd.config import load_config, resolve_path  # noqa: E402
from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402


DEFAULT_ENDPOINTS = ("death", "adverse", "adverse_or_death")
ENDPOINTS = DEFAULT_ENDPOINTS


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
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class ECGPrognosisDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cls: np.ndarray, patches: np.ndarray, task: str, horizon: int) -> None:
        self.df = df.reset_index(drop=True)
        self.cls = cls
        self.patches = patches
        self.task = task.upper()
        self.horizon = int(horizon)
        prefix = f"{self.task}_ecg_prog"
        labels, masks = [], []
        for endpoint in ENDPOINTS:
            y_col = f"{prefix}_{endpoint}_{self.horizon}y"
            m_col = f"{y_col}_eligible"
            labels.append(pd.to_numeric(self.df[y_col], errors="coerce").to_numpy(np.float32))
            masks.append(pd.to_numeric(self.df[m_col], errors="coerce").to_numpy(np.float32))
        self.labels = np.stack(labels, axis=1)
        self.masks = np.stack(masks, axis=1)
        self.labels = np.nan_to_num(self.labels, nan=0.0).astype(np.float32)
        self.masks = np.nan_to_num(self.masks, nan=0.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row_idx = int(self.df.iloc[idx]["row_idx"])
        return (
            torch.as_tensor(np.array(self.cls[row_idx], copy=True), dtype=torch.float32),
            torch.as_tensor(np.array(self.patches[row_idx], copy=True), dtype=torch.float32),
            torch.as_tensor(self.labels[idx], dtype=torch.float32),
            torch.as_tensor(self.masks[idx], dtype=torch.float32),
            int(self.df.iloc[idx]["eid"]),
        )


class PrognosisPatchHead(nn.Module):
    def __init__(self, encoder_head: nn.Module, hidden_dim: int, n_tasks: int, dropout: float) -> None:
        super().__init__()
        self.encoder_head = encoder_head
        self.out = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_tasks),
        )

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.out(self.encoder_head.encode(cls, patches))


def safe_auc(y: np.ndarray, p: np.ndarray, kind: str = "roc") -> float:
    y = y.astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, p))
    return float(average_precision_score(y, p))


def masked_loss(logits: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    raw = nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="none")
    return (raw * masks).sum() / masks.sum().clamp_min(1.0)


def pos_weights(df: pd.DataFrame, task: str, horizon: int) -> torch.Tensor:
    weights = []
    prefix = f"{task.upper()}_ecg_prog"
    for endpoint in ENDPOINTS:
        y_col = f"{prefix}_{endpoint}_{horizon}y"
        m_col = f"{y_col}_eligible"
        y = pd.to_numeric(df[y_col], errors="coerce")
        m = pd.to_numeric(df[m_col], errors="coerce").fillna(0).astype(bool)
        pos = float(y[m].fillna(0).sum())
        neg = float(m.sum() - pos)
        weights.append(neg / max(pos, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(df: pd.DataFrame, task: str, horizon: int, target_pos_frac: float) -> WeightedRandomSampler:
    prefix = f"{task.upper()}_ecg_prog"
    any_pos = np.zeros(len(df), dtype=bool)
    for endpoint in ENDPOINTS:
        y_col = f"{prefix}_{endpoint}_{horizon}y"
        m_col = f"{y_col}_eligible"
        y = pd.to_numeric(df[y_col], errors="coerce").fillna(0).to_numpy(float)
        m = pd.to_numeric(df[m_col], errors="coerce").fillna(0).to_numpy(float)
        any_pos |= (y == 1) & (m == 1)
    n_pos = int(any_pos.sum())
    n_neg = int(len(any_pos) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return WeightedRandomSampler(torch.ones(len(df)), num_samples=len(df), replacement=True)
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(any_pos, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def aggregate_eid(pred: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eids = pred["eid"]
    unique = np.unique(eids)
    scores = np.zeros((len(unique), len(ENDPOINTS)), dtype=np.float32)
    labels = np.zeros_like(scores)
    masks = np.zeros_like(scores)
    for i, eid in enumerate(unique):
        row = eids == eid
        scores[i] = pred["scores"][row].mean(axis=0)
        labels[i] = pred["labels"][row][0]
        masks[i] = pred["masks"][row][0]
    return unique, scores, labels, masks


def evaluate(pred: dict) -> dict:
    eids, scores, labels, masks = aggregate_eid(pred)
    metrics: dict[str, float] = {}
    aurocs, auprcs = [], []
    for j, endpoint in enumerate(ENDPOINTS):
        sel = masks[:, j] > 0
        y = labels[sel, j].astype(int)
        p = scores[sel, j]
        metrics[f"{endpoint}_auroc"] = safe_auc(y, p)
        metrics[f"{endpoint}_auprc"] = safe_auc(y, p, "pr")
        metrics[f"{endpoint}_positive_rate"] = float(y.mean()) if len(y) else float("nan")
        metrics[f"{endpoint}_n"] = int(len(y))
        if not np.isnan(metrics[f"{endpoint}_auroc"]):
            aurocs.append(metrics[f"{endpoint}_auroc"])
        if not np.isnan(metrics[f"{endpoint}_auprc"]):
            auprcs.append(metrics[f"{endpoint}_auprc"])
    metrics["mean_auroc"] = float(np.mean(aurocs)) if aurocs else float("nan")
    metrics["mean_auprc"] = float(np.mean(auprcs)) if auprcs else float("nan")
    metrics["n_eids"] = int(len(eids))
    return metrics


def train_epoch(model, loader, optimizer, device, weight, desc: str) -> float:
    model.train()
    losses = []
    for cls, patches, labels, masks, _ in tqdm(loader, desc=desc, leave=False):
        cls = cls.to(device)
        patches = patches.to(device)
        labels = labels.to(device)
        masks = masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = masked_loss(model(cls, patches), labels, masks, weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, loader, device) -> dict:
    model.eval()
    all_eids, all_scores, all_labels, all_masks = [], [], [], []
    for cls, patches, labels, masks, eids in tqdm(loader, desc="predict", leave=False):
        scores = torch.sigmoid(model(cls.to(device), patches.to(device))).cpu().numpy()
        all_eids.extend(eids.tolist() if hasattr(eids, "tolist") else list(eids))
        all_scores.append(scores)
        all_labels.append(labels.numpy())
        all_masks.append(masks.numpy())
    return {
        "eid": np.asarray(all_eids),
        "scores": np.concatenate(all_scores),
        "labels": np.concatenate(all_labels),
        "masks": np.concatenate(all_masks),
    }


def load_frame(feature_dir: Path, task: str, horizon: int, label_csv: Path | None = None,
               split_override: Path | None = None, split_override_col: str = "stroke_stratified_split") -> pd.DataFrame:
    meta = pd.read_csv(feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    label_path = label_csv or (ROOT / "ukb_all" / "ecg_af_ihd_prognosis_labels.csv")
    labels = pd.read_csv(label_path, low_memory=False)
    labels["eid"] = pd.to_numeric(labels["eid"], errors="coerce")
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce")
    prefix = f"{task.upper()}_ecg_prog"
    cohort_col = f"{task.upper()}_ecg_prognosis_cohort"
    keep = list(dict.fromkeys(["eid", cohort_col] + [c for c in labels.columns if c.startswith(prefix)]))
    df = meta.merge(labels[keep], on="eid", how="inner")
    df = df[df[cohort_col] == 1].copy()
    eligible_cols = [f"{prefix}_{endpoint}_{horizon}y_eligible" for endpoint in ENDPOINTS]
    df = df[df[eligible_cols].fillna(0).sum(axis=1) > 0].copy()
    if split_override is not None:
        ov = pd.read_csv(split_override, low_memory=False)
        ov["eid"] = pd.to_numeric(ov["eid"], errors="coerce")
        ov = ov[["eid", split_override_col]].rename(columns={split_override_col: "split_new"})
        df = df.merge(ov, on="eid", how="inner")
        df["split"] = df["split_new"]
        df = df.drop(columns=["split_new"])
        print(f"[ecg-prognosis] applied split override from {split_override} col={split_override_col}: "
              f"{df.drop_duplicates('eid')['split'].value_counts().to_dict()}")
    return df


def make_loaders(df: pd.DataFrame, cls: np.ndarray, patches: np.ndarray, task: str, horizon: int, args, device):
    loaders = {}
    frames = {}
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split].copy().reset_index(drop=True)
        frames[split] = split_df
        ds = ECGPrognosisDataset(split_df, cls, patches, task, horizon)
        if split == "train" and args.train_pos_frac > 0:
            sampler = make_weighted_sampler(split_df, task, horizon, args.train_pos_frac)
            loaders[split] = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=device.type == "cuda")
        else:
            loaders[split] = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    return loaders, frames


def run_task(task: str, args, device: torch.device, cfg: dict) -> dict:
    project_root = Path(cfg["project_root"])
    feature_dir = resolve_path(project_root, args.feature_dir)
    label_csv = Path(args.label_csv)
    if not label_csv.is_absolute():
        label_csv = ROOT / label_csv
    split_override = getattr(args, "split_override", None)
    split_override_col = getattr(args, "split_override_col", "stroke_stratified_split")
    df = load_frame(feature_dir, task, args.horizon, label_csv,
                    split_override=split_override, split_override_col=split_override_col)
    print(f"[ecg-prognosis:{task}] rows={len(df)} eids={df['eid'].nunique()} splits={df.drop_duplicates('eid')['split'].value_counts().to_dict()}")
    if args.dry_run:
        return {}

    cls = np.load(feature_dir / "cls.npy", mmap_mode="r")
    patches = np.load(feature_dir / "patches.npy", mmap_mode="r")
    loaders, frames = make_loaders(df, cls, patches, task, args.horizon, args, device)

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
    model = PrognosisPatchHead(base, args.mlp_hidden, len(ENDPOINTS), args.dropout).to(device)
    if args.init_ecg_ckpt:
        init_path = Path(args.init_ecg_ckpt)
        if not init_path.is_absolute():
            init_path = ROOT / init_path
        ckpt = torch.load(init_path, map_location=device)
        state = ckpt.get("model", ckpt)
        current = model.encoder_head.state_dict()
        compatible = {
            k: v for k, v in state.items()
            if k in current and tuple(current[k].shape) == tuple(v.shape)
        }
        skipped = sorted(set(state) - set(compatible))
        missing, unexpected = model.encoder_head.load_state_dict(compatible, strict=False)
        print(
            f"[ecg-prognosis:{task}] initialized encoder_head from {init_path} "
            f"epoch={ckpt.get('epoch', 'NA')} compatible={len(compatible)} "
            f"skipped={len(skipped)} missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )
    if args.freeze_encoder_head:
        for p in model.encoder_head.parameters():
            p.requires_grad = False
        print(f"[ecg-prognosis:{task}] frozen encoder_head; training prognosis output head only", flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    weight = pos_weights(frames["train"], task, args.horizon).to(device)

    endpoint_tag = "_".join(ENDPOINTS)
    base_tag = f"ecg_prognosis_{task}_{args.horizon}y_{args.feature_tag}_{args.head_type}"
    tag = args.out_tag or (base_tag if ENDPOINTS == DEFAULT_ENDPOINTS else f"{base_tag}_{endpoint_tag}")
    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / tag
    metric_root = resolve_path(project_root, cfg["outputs"]["metric_dir"])
    pred_root = resolve_path(project_root, cfg["outputs"]["prediction_dir"])
    for p in [out_root, metric_root, pred_root]:
        p.mkdir(parents=True, exist_ok=True)
    history_path = out_root / "history.csv"
    best_path = out_root / "best.pt"

    best_score = -float("inf")
    bad = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, device, weight, f"{task} ecg prog {epoch}")
        val_metrics = evaluate(predict(model, loaders["val"], device))
        score = float(val_metrics["mean_auroc"])
        append_csv(history_path, {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        if score > best_score + args.min_delta:
            best_score = score
            bad = 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "args": vars(args), "best_score": best_score}, best_path)
        else:
            bad += 1
        print(f"[ecg-prognosis:{task}] epoch={epoch} loss={loss:.4f} val_mean_auroc={score:.4f} best={best_score:.4f} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"[ecg-prognosis:{task}] loaded best epoch {ckpt['epoch']}")

    all_metrics, pred_frames = {}, []
    for split, loader in loaders.items():
        pred = predict(model, loader, device)
        metrics = evaluate(pred)
        all_metrics[split] = metrics
        eids, scores, labels, masks = aggregate_eid(pred)
        rows = []
        for i, eid in enumerate(eids):
            row = {"eid": int(eid), "split": split}
            for j, endpoint in enumerate(ENDPOINTS):
                row[f"{endpoint}_score"] = float(scores[i, j])
                row[f"{endpoint}_label"] = int(labels[i, j])
                row[f"{endpoint}_eligible"] = int(masks[i, j])
            rows.append(row)
        pred_frames.append(pd.DataFrame(rows))

    save_json(metric_root / f"{tag}_metrics.json", all_metrics)
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_root / f"{tag}_predictions.csv", index=False)
    print(f"[ecg-prognosis:{task}] test metrics: {json.dumps(all_metrics['test'], indent=2)}")
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECG-only prognosis head on cached PULSE patch embeddings.")
    parser.add_argument("--config", default="modeling/configs/lowq_residual_fusion.yaml")
    parser.add_argument("--feature-dir", default="modeling/outputs/features/pulse_patch_lowq")
    parser.add_argument("--feature-tag", default="pulse_patch_lowq")
    parser.add_argument("--label-csv", default="ukb_all/ecg_af_ihd_prognosis_labels.csv")
    parser.add_argument("--tasks", nargs="+", choices=["af", "ihd"], default=["af", "ihd"])
    parser.add_argument("--endpoints", nargs="+", default=list(DEFAULT_ENDPOINTS), help="Endpoint suffixes under TASK_ecg_prog, e.g. death adverse adverse_or_death or hf stroke.")
    parser.add_argument("--out-tag", default=None, help="Optional fixed output tag. Use only for one-task/single-run jobs.")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--head-type", choices=["attention", "cnn", "multiscale", "transformer", "lead"], default="cnn")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=5e-4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cnn-channels", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=6)
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--n-queries", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--no-cls", action="store_true")
    parser.add_argument("--init-ecg-ckpt", default=None, help="Optional best ECG patch-head checkpoint used to initialize encoder_head.")
    parser.add_argument("--freeze-encoder-head", action="store_true", help="Freeze initialized patch encoder/head and train only the prognosis output head.")
    parser.add_argument("--train-pos-frac", type=float, default=0.35)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--split-override", type=Path, default=None,
                        help="CSV with 'eid' and a split column to override the default metadata split.")
    parser.add_argument("--split-override-col", type=str, default="stroke_stratified_split",
                        help="Column name in --split-override CSV to use as split.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the config's split.seed for training-run randomness (weight init, "
                        "data order). Default preserves prior behavior (uses config seed).")
    args = parser.parse_args()

    global ENDPOINTS
    ENDPOINTS = tuple(args.endpoints)

    cfg = load_config(args.config)
    seed_everything(int(args.seed) if args.seed is not None else int(cfg["split"]["seed"]))
    device = get_device(args.device)
    print(f"[ecg-prognosis] device={device} feature_dir={args.feature_dir} head={args.head_type}")
    results = {task: run_task(task, args, device, cfg) for task in args.tasks}
    if not args.dry_run:
        print(json.dumps({k: v["test"] for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
