#!/usr/bin/env python3
"""Train raw ECG signal-only heads on standardized UKB signal shards."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "code15_mortality_5y": {
        "split_col": "split",
        "labels": ["mortality_5y"],
        "masks": ["eligible_mortality_5y"],
        "names": ["CODE15_mortality_5y"],
    },
    "af_prevalent": {
        "split_col": "split",
        "labels": ["AF"],
        "masks": [None],
        "names": ["AF_prevalent"],
    },
    "ihd_prevalent": {
        "split_col": "split",
        "labels": ["IHD"],
        "masks": [None],
        "names": ["IHD_prevalent"],
    },
    "af_5y": {
        "split_col": "split",
        "labels": ["AF_5y"],
        "masks": ["eligible_AF_5y"],
        "names": ["AF_5y_incident"],
    },
    "ihd_5y": {
        "split_col": "split",
        "labels": ["IHD_5y"],
        "masks": ["eligible_IHD_5y"],
        "names": ["IHD_5y_incident"],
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
    p.add_argument("--code15-manifest", default="ecg-signal-modeling/outputs/signal_data/code15/manifest.csv")
    p.add_argument("--signal-root", default="ecg-signal-modeling/outputs/signal_data")
    p.add_argument("--signal-cache", default="", help="Optional cache npz with `signals` and `ids` aligned by eid/record_id.")
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--arch", choices=["raw_cnn", "raw_resnet", "raw_inception", "dsp_mlp"], default="raw_cnn")
    p.add_argument("--out-tag", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--target-len", type=int, default=1000)
    p.add_argument("--preload", action="store_true", help="Preload downsampled signals for this task split into RAM.")
    p.add_argument("--cache-shards", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--loss", choices=["bce", "focal"], default="bce")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--pos-weight-cap", type=float, default=100.0)
    p.add_argument("--select-metric", choices=["auroc", "auprc"], default="auroc")
    p.add_argument("--signal-noise", type=float, default=0.0)
    p.add_argument("--time-mask", type=float, default=0.0, help="Fraction of time points to zero in one random contiguous mask.")
    p.add_argument("--lead-dropout", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="Optional per-split row limit for smoke tests.")
    p.add_argument("--init-checkpoint", default="", help="Optional checkpoint to initialize compatible model weights.")
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze all non-head parameters after loading/init.")
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_auc(y, p, kind="roc"):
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


def stable_split(value: object, seed: int) -> str:
    key = f"{value}_{seed}".encode("utf-8")
    bucket = int(hashlib.md5(key).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def build_code15_mortality_manifest(path: Path, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["timey"] = pd.to_numeric(df["timey"], errors="coerce")
    death_raw = df["death"].astype(str).str.lower()
    death = death_raw.map({"true": 1, "false": 0, "1": 1, "0": 0})
    df["death_bool"] = death
    eligible = df["timey"].notna() & df["death_bool"].notna() & ((df["timey"] >= 5.0) | (df["death_bool"] == 1))
    df = df[eligible].copy()
    df["mortality_5y"] = ((df["death_bool"] == 1) & (df["timey"] <= 5.0)).astype(int)
    df["eligible_mortality_5y"] = 1
    split_id = df["patient_id"].fillna(df["record_id"]).astype(str)
    df["split"] = [stable_split(x, seed) for x in split_id]
    df["eid"] = pd.to_numeric(df["record_id"], errors="coerce").fillna(0).astype(int)
    return df


def preprocess_signal(signal: np.ndarray, target_len: int) -> np.ndarray:
    x = signal.astype(np.float32, copy=False)
    if target_len and x.shape[-1] != target_len:
        old_len = x.shape[-1]
        if old_len % target_len == 0:
            factor = old_len // target_len
            x = x.reshape(x.shape[0], target_len, factor).mean(axis=-1)
        else:
            old_grid = np.linspace(0.0, 1.0, old_len, dtype=np.float32)
            new_grid = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            x = np.vstack([np.interp(new_grid, old_grid, lead).astype(np.float32) for lead in x])
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return ((x - mean) / np.maximum(std, 1e-6)).astype(np.float32, copy=False)


def dsp_features(signal: np.ndarray) -> np.ndarray:
    x = signal.astype(np.float32, copy=False)
    diff1 = np.diff(x, axis=-1)
    diff2 = np.diff(diff1, axis=-1)
    chunks = np.array_split(x, 10, axis=-1)
    feats = [
        x.mean(axis=-1),
        x.std(axis=-1),
        np.median(x, axis=-1),
        np.percentile(x, 5, axis=-1),
        np.percentile(x, 95, axis=-1),
        np.max(x, axis=-1) - np.min(x, axis=-1),
        np.sqrt(np.mean(diff1 * diff1, axis=-1)),
        np.sqrt(np.mean(diff2 * diff2, axis=-1)),
        np.mean(np.abs(x), axis=-1),
        np.mean(np.abs(x) > 2.0, axis=-1),
        np.stack([c.std(axis=-1) for c in chunks], axis=-1).mean(axis=-1),
        np.stack([c.std(axis=-1) for c in chunks], axis=-1).std(axis=-1),
    ]
    lead_feats = np.concatenate(feats, axis=0)
    corr = np.corrcoef(x)
    corr_vals = corr[:12, :12][np.triu_indices(12, 1)]
    corr_mean = float(np.nanmean(corr_vals)) if np.isfinite(corr_vals).any() else 0.0
    global_feats = np.asarray(
        [
            x.std(),
            np.max(x) - np.min(x),
            np.mean(np.abs(x) > 2.0),
            corr_mean,
        ],
        dtype=np.float32,
    )
    return np.concatenate([lead_feats, global_feats]).astype(np.float32, copy=False)


class RawSignalDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        spec: dict,
        signal_root: Path,
        target_len: int,
        arch: str,
        preload: bool,
        cache_shards: int,
        signal_cache: np.ndarray | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.signal_root = signal_root
        self.target_len = target_len
        self.arch = arch
        self.signal_cache = signal_cache
        self.cache_shards = max(1, int(cache_shards))
        self._shards: OrderedDict[str, np.ndarray] = OrderedDict()
        self.label_cols = spec["labels"]
        self.mask_cols = spec["masks"]
        labels = []
        masks = []
        for label_col, mask_col in zip(self.label_cols, self.mask_cols):
            labels.append(pd.to_numeric(self.df[label_col], errors="coerce").fillna(0).to_numpy(np.float32))
            if mask_col is None:
                masks.append(np.ones(len(self.df), dtype=np.float32))
            else:
                masks.append(pd.to_numeric(self.df[mask_col], errors="coerce").fillna(0).to_numpy(np.float32))
        self.y = np.stack(labels, axis=1)
        self.m = np.stack(masks, axis=1)
        self.preloaded = None
        if preload:
            rows = [self._load_processed(i) for i in tqdm(range(len(self.df)), desc="preload", leave=False)]
            self.preloaded = np.stack(rows).astype(np.float16 if arch != "dsp_mlp" else np.float32)
            self._close_shards()

    def __len__(self):
        return len(self.df)

    def _close_shards(self) -> None:
        self._shards.clear()

    def _get_shard(self, shard_path: str):
        if shard_path in self._shards:
            self._shards.move_to_end(shard_path)
            return self._shards[shard_path]
        path = self.signal_root / shard_path
        with np.load(path) as z:
            signals = z["signals"].astype(np.float32, copy=False)
        self._shards[shard_path] = signals
        if len(self._shards) > self.cache_shards:
            self._shards.popitem(last=False)
        return signals

    def _load_processed(self, idx: int) -> np.ndarray:
        row = self.df.iloc[idx]
        if self.signal_cache is not None:
            signal = self.signal_cache[int(row["cache_index"])].astype(np.float32, copy=False)
            if self.arch == "dsp_mlp":
                return dsp_features(signal)
            return signal
        signals = self._get_shard(str(row["shard_path"]))
        signal = signals[int(row["shard_index"])]
        signal = preprocess_signal(signal, self.target_len)
        if self.arch == "dsp_mlp":
            return dsp_features(signal)
        return signal

    def __getitem__(self, idx: int):
        x = self.preloaded[idx] if self.preloaded is not None else self._load_processed(idx)
        return (
            torch.as_tensor(x, dtype=torch.float32),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(self.m[idx], dtype=torch.float32),
            int(self.df.iloc[idx]["eid"] if "eid" in self.df.columns else self.df.iloc[idx]["record_id"]),
        )


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, ch: int, kernel: int = 7):
        super().__init__()
        self.net = nn.Sequential(ConvBlock(ch, ch, kernel), nn.Conv1d(ch, ch, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(ch))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class RawSignalHead(nn.Module):
    def __init__(self, arch: str, n_out: int, channels: int, hidden: int, dropout: float, dsp_dim: int = 148):
        super().__init__()
        self.arch = arch
        if arch == "dsp_mlp":
            self.encoder = None
            rep_dim = dsp_dim
        elif arch == "raw_cnn":
            self.encoder = nn.Sequential(
                ConvBlock(12, channels, 15, stride=2),
                ConvBlock(channels, channels, 9, stride=2),
                ConvBlock(channels, channels * 2, 7, stride=2),
                ConvBlock(channels * 2, channels * 2, 5, stride=2),
            )
            rep_dim = channels * 4
        elif arch == "raw_resnet":
            self.stem = ConvBlock(12, channels, 15, stride=2)
            self.stage1 = nn.Sequential(ResidualBlock(channels), ResidualBlock(channels))
            self.down1 = ConvBlock(channels, channels * 2, 9, stride=2)
            self.stage2 = nn.Sequential(ResidualBlock(channels * 2), ResidualBlock(channels * 2))
            self.down2 = ConvBlock(channels * 2, channels * 2, 7, stride=2)
            rep_dim = channels * 4
        elif arch == "raw_inception":
            self.branch3 = ConvBlock(12, channels, 3, stride=2)
            self.branch7 = ConvBlock(12, channels, 7, stride=2)
            self.branch15 = ConvBlock(12, channels, 15, stride=2)
            self.mix = nn.Sequential(
                ConvBlock(channels * 3, channels * 2, 1),
                ConvBlock(channels * 2, channels * 2, 9, stride=2),
                ConvBlock(channels * 2, channels * 2, 7, stride=2),
            )
            rep_dim = channels * 4
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(
            nn.LayerNorm(rep_dim),
            nn.Linear(rep_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        if self.arch == "dsp_mlp":
            rep = x
        elif self.arch == "raw_resnet":
            z = self.stem(x)
            z = self.stage1(z)
            z = self.down1(z)
            z = self.stage2(z)
            z = self.down2(z)
            rep = torch.cat([z.mean(-1), z.max(-1).values], dim=1)
        elif self.arch == "raw_inception":
            z = torch.cat([self.branch3(x), self.branch7(x), self.branch15(x)], dim=1)
            z = self.mix(z)
            rep = torch.cat([z.mean(-1), z.max(-1).values], dim=1)
        else:
            z = self.encoder(x)
            rep = torch.cat([z.mean(-1), z.max(-1).values], dim=1)
        return self.head(rep)


def make_loader(ds: RawSignalDataset, batch_size: int, train: bool, pos_frac: float, num_workers: int):
    if not train:
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    any_pos = ((ds.y == 1) & (ds.m == 1)).any(axis=1)
    n_pos = int(any_pos.sum())
    n_neg = len(any_pos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    w_pos = float(pos_frac / (1.0 - pos_frac)) * float(n_neg / n_pos)
    weights = np.where(any_pos, w_pos, 1.0).astype(np.float32)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)


def masked_loss(logits, y, m, pos_weight, args):
    raw = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight.to(y.device))
    if args.loss == "focal":
        prob = torch.sigmoid(logits)
        p_t = prob * y + (1.0 - prob) * (1.0 - y)
        raw = raw * (1.0 - p_t).clamp_min(1e-6).pow(args.focal_gamma)
    return (raw * m).sum() / m.sum().clamp_min(1.0)


def augment_signal(x, args):
    if args.signal_noise > 0 and x.ndim == 3:
        x = x + torch.randn_like(x) * args.signal_noise
    if args.lead_dropout > 0 and x.ndim == 3:
        keep = (torch.rand(x.shape[:2], device=x.device) >= args.lead_dropout).unsqueeze(-1)
        all_dropped = ~keep.squeeze(-1).any(dim=1)
        if all_dropped.any():
            rescue = torch.randint(0, x.shape[1], (int(all_dropped.sum()),), device=x.device)
            keep[all_dropped, rescue, 0] = True
        x = x * keep.to(x.dtype)
    if args.time_mask > 0 and x.ndim == 3:
        width = max(1, int(x.shape[-1] * args.time_mask))
        start = torch.randint(0, max(1, x.shape[-1] - width + 1), (x.shape[0],), device=x.device)
        for i, s in enumerate(start.tolist()):
            x[i, :, s : s + width] = 0
    return x


def load_compatible_checkpoint(model: nn.Module, checkpoint_path: Path) -> None:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_state = state["model"] if isinstance(state, dict) and "model" in state else state
    current = model.state_dict()
    compatible = {
        k: v
        for k, v in raw_state.items()
        if k in current and tuple(v.shape) == tuple(current[k].shape) and not k.startswith("head.")
    }
    missing = model.load_state_dict(compatible, strict=False)
    print(
        json.dumps(
            {
                "loaded_checkpoint": str(checkpoint_path),
                "compatible_tensors": len(compatible),
                "missing_tensors": len(missing.missing_keys),
                "unexpected_tensors": len(missing.unexpected_keys),
            },
            indent=2,
        ),
        flush=True,
    )


def freeze_backbone(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("head.")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    eids, ys, ms, ps = [], [], [], []
    for x, y, m, batch_eids in tqdm(loader, desc="predict", leave=False):
        logits = model(x.to(device))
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
        out[f"{prefix}_{name}_auroc"] = safe_auc(y[sel, j], p[sel, j]) if sel.any() else float("nan")
        out[f"{prefix}_{name}_auprc"] = safe_auc(y[sel, j], p[sel, j], "pr") if sel.any() else float("nan")
    vals = [v for k, v in out.items() if k.endswith("_auroc") and np.isfinite(v)]
    out[f"{prefix}_mean_auroc"] = float(np.mean(vals)) if vals else float("nan")
    return out


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_arg(args.device)
    spec = TASKS[args.task]

    if args.task == "code15_mortality_5y":
        df = build_code15_mortality_manifest(ROOT / args.code15_manifest, args.seed)
    else:
        df = pd.read_csv(ROOT / args.manifest)
    df = df[df[spec["split_col"]].isin(["train", "val", "test"])].copy()
    if args.limit > 0:
        df = (
            df.groupby(spec["split_col"], group_keys=False)
            .head(args.limit)
            .copy()
        )
    names = spec["names"]
    n_out = len(names)
    signal_root = ROOT / args.signal_root
    signal_cache = None
    if args.signal_cache:
        cache = np.load(ROOT / args.signal_cache)
        signal_cache = cache["signals"]
        cache_ids = cache["ids"].astype(int)
        id_col = "eid" if "eid" in df.columns else "record_id"
        index_df = pd.DataFrame({id_col: cache_ids, "cache_index": np.arange(len(cache_ids))})
        df = df.merge(index_df, on=id_col, how="inner")

    split_dfs = {name: df[df[spec["split_col"]] == name].copy() for name in ["train", "val", "test"]}
    train_ds = RawSignalDataset(split_dfs["train"], spec, signal_root, args.target_len, args.arch, args.preload, args.cache_shards, signal_cache)
    val_ds = RawSignalDataset(split_dfs["val"], spec, signal_root, args.target_len, args.arch, args.preload, args.cache_shards, signal_cache)
    test_ds = RawSignalDataset(split_dfs["test"], spec, signal_root, args.target_len, args.arch, args.preload, args.cache_shards, signal_cache)
    train_loader = make_loader(train_ds, args.batch_size, True, args.pos_frac, args.num_workers)
    train_eval_loader = make_loader(train_ds, args.batch_size, False, args.pos_frac, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.pos_frac, args.num_workers)
    test_loader = make_loader(test_ds, args.batch_size, False, args.pos_frac, args.num_workers)

    pos = train_ds.y * train_ds.m
    neg = (1 - train_ds.y) * train_ds.m
    pos_weight = torch.as_tensor(np.clip(neg.sum(0) / np.maximum(pos.sum(0), 1.0), 1.0, args.pos_weight_cap), dtype=torch.float32)
    dsp_dim = int(train_ds[0][0].numel()) if args.arch == "dsp_mlp" else 148
    model = RawSignalHead(args.arch, n_out, args.channels, args.hidden, args.dropout, dsp_dim=dsp_dim).to(device)
    if args.init_checkpoint:
        load_compatible_checkpoint(model, ROOT / args.init_checkpoint)
    if args.freeze_backbone:
        freeze_backbone(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)

    tag = args.out_tag or f"rawsignal_{args.task}_{args.arch}"
    out_dir = ROOT / "ecg-signal-modeling" / "outputs" / "models" / tag
    pred_dir = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
    metric_dir = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    best_val = -np.inf
    bad = 0
    best_path = out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, m, _ in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            opt.zero_grad(set_to_none=True)
            x = augment_signal(x.to(device), args)
            y = y.to(device)
            m = m.to(device)
            logits = model(x)
            loss = masked_loss(logits, y, m, pos_weight, args)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        _, vy, vm, vp = predict(model, val_loader, device)
        val_metrics = metrics_for(names, vy, vm, vp, "val")
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metrics}
        append_csv(out_dir / "history.csv", row)
        score_key = "val_mean_auroc"
        if args.select_metric == "auprc":
            vals = [v for k, v in val_metrics.items() if k.endswith("_auprc") and np.isfinite(v)]
            score = float(np.mean(vals)) if vals else float("nan")
        else:
            score = val_metrics[score_key]
        if (not best_path.exists()) or (np.isfinite(score) and score > best_val):
            best_val = float(score) if np.isfinite(score) else best_val
            bad = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "val_metrics": val_metrics}, best_path)
        else:
            bad += 1
        if bad >= args.patience:
            break

    state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    all_rows = []
    final_metrics = {
        "best_val_selection_score": float(best_val),
        "selection_metric": args.select_metric,
        "task": args.task,
        "arch": args.arch,
    }
    for split_name, loader in [("train", train_eval_loader), ("val", val_loader), ("test", test_loader)]:
        eids, y, m, p = predict(model, loader, device)
        final_metrics.update(metrics_for(names, y, m, p, split_name))
        for i, eid in enumerate(eids):
            row = {"eid": int(eid), "split": split_name}
            for j, name in enumerate(names):
                row[f"{name}_label"] = int(y[i, j])
                row[f"{name}_eligible"] = int(m[i, j])
                row[f"{name}_score"] = float(p[i, j])
            all_rows.append(row)
    pd.DataFrame(all_rows).to_csv(pred_dir / f"{tag}_predictions.csv", index=False)
    (metric_dir / f"{tag}_metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()
