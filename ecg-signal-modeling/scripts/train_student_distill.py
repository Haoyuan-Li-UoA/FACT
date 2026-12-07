#!/usr/bin/env python3
"""Train a small raw-ECG student with ECGFounder and handcrafted-feature supervision."""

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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
TASKS = {
    "af_prevalent": {"split_col": "split", "labels": ["AF"], "masks": [None], "names": ["AF_prevalent"]},
    "ihd_prevalent": {"split_col": "split", "labels": ["IHD"], "masks": [None], "names": ["IHD_prevalent"]},
    "af_5y": {"split_col": "split", "labels": ["AF_5y"], "masks": ["eligible_AF_5y"], "names": ["AF_5y_incident"]},
    "ihd_5y": {"split_col": "split", "labels": ["IHD_5y"], "masks": ["eligible_IHD_5y"], "names": ["IHD_5y_incident"]},
    "af_hf": {"split_col": "af_hf_split", "labels": ["AF_HF_5y"], "masks": ["eligible_AF_HF_5y"], "names": ["AF_HF_5y"]},
    "ihd_death": {
        "split_col": "ihd_death_split",
        "labels": ["IHD_death_5y"],
        "masks": ["eligible_IHD_death_5y"],
        "names": ["IHD_death_5y"],
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--manifest", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache", default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--handcrafted", default="ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv")
    p.add_argument("--teacher-12", default="ecg-signal-modeling/outputs/features/ecgfounder_12lead_ukb_signal_tasks.npz")
    p.add_argument("--teacher-leads", default="ecg-signal-modeling/outputs/features/ecgfounder_1lead_by12_ukb_signal_tasks.npz")
    p.add_argument("--out-tag", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--token-dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--n-transformer-layers", type=int, default=1)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--pos-weight-cap", type=float, default=100.0)
    p.add_argument("--lambda-feature", type=float, default=0.05)
    p.add_argument("--lambda-lead-distill", type=float, default=0.1)
    p.add_argument("--lambda-global-distill", type=float, default=0.05)
    p.add_argument("--pretrain-only", action="store_true", help="Train only handcrafted-feature and ECGFounder distillation losses.")
    p.add_argument("--init-checkpoint", default="", help="Optional student checkpoint to initialize from before training.")
    p.add_argument("--load-disease-head", action="store_true", help="Also load disease_head tensors from --init-checkpoint.")
    p.add_argument("--select-metric", choices=["auroc", "auprc"], default="auroc")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="Optional per-split row limit for smoke tests.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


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


def feature_groups(columns: list[str]) -> tuple[list[str], list[str]]:
    lead_prefixes = tuple(f"{lead}_" for lead in LEADS)
    lead_cols = [c for c in columns if c.startswith(lead_prefixes)]
    global_cols = [c for c in columns if c not in lead_cols]
    return lead_cols, global_cols


def load_aligned_frame(args: argparse.Namespace, spec: dict):
    df = pd.read_csv(ROOT / args.manifest)
    df["manifest_index"] = np.arange(len(df), dtype=np.int64)
    df = df[df[spec["split_col"]].isin(["train", "val", "test"])].copy()

    signal_cache = np.load(ROOT / args.signal_cache)
    signals = signal_cache["signals"]

    hc = pd.read_csv(ROOT / args.handcrafted, low_memory=False)
    feat_cols = [c for c in hc.columns if c not in {"eid", "instance"}]
    if hc["eid"].duplicated().any():
        if "instance" in hc.columns:
            hc = hc.sort_values(["eid", "instance"], ascending=[True, False])
        hc = hc.drop_duplicates("eid", keep="first")
    hc = hc[["eid"] + feat_cols].copy()
    df = df.merge(hc, on="eid", how="inner")

    teacher12 = np.load(ROOT / args.teacher_12)
    teacher_leads = np.load(ROOT / args.teacher_leads)
    if len(signals) != len(teacher12["eids"]) or len(signals) != len(teacher_leads["eids"]):
        raise ValueError("Signal and ECGFounder caches must be aligned to the same manifest length.")
    idx = df["manifest_index"].to_numpy(np.int64)
    if not np.array_equal(signal_cache["ids"][idx].astype(int), df["eid"].to_numpy(int)):
        raise ValueError("Signal cache is not aligned to manifest row order.")
    if not np.array_equal(teacher12["eids"][idx].astype(int), df["eid"].to_numpy(int)):
        raise ValueError("12-lead ECGFounder cache is not aligned to manifest row order.")
    if not np.array_equal(teacher_leads["eids"][idx].astype(int), df["eid"].to_numpy(int)):
        raise ValueError("1-lead-by-12 ECGFounder cache is not aligned to manifest row order.")

    if args.limit > 0:
        df = df.groupby(spec["split_col"], group_keys=False).head(args.limit).copy()

    train_mask = df[spec["split_col"]].to_numpy() == "train"
    raw_feat = df[feat_cols].to_numpy(np.float32)
    finite = np.isfinite(raw_feat)
    fill = np.where(finite, raw_feat, np.nan)
    med = np.nanmedian(fill[train_mask], axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    filled = np.where(finite, raw_feat, med)
    scaler = StandardScaler()
    filled[train_mask] = scaler.fit_transform(filled[train_mask])
    filled[~train_mask] = scaler.transform(filled[~train_mask])
    filled = filled.astype(np.float32)
    finite = finite.astype(np.float32)

    df = df.reset_index(drop=True)
    return df, signals, teacher12, teacher_leads, feat_cols, filled, finite


class StudentDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        spec: dict,
        signals: np.ndarray,
        teacher12,
        teacher_leads,
        features_z: np.ndarray,
        feature_mask: np.ndarray,
        row_indices: np.ndarray,
    ):
        self.df = df.iloc[row_indices].reset_index(drop=True)
        self.signals = signals
        self.teacher12_features = teacher12["features"]
        self.teacher_lead_features = teacher_leads["lead_features"]
        self.features_z = features_z[row_indices]
        self.feature_mask = feature_mask[row_indices]
        self.label_cols = spec["labels"]
        self.mask_cols = spec["masks"]
        labels, masks = [], []
        for label_col, mask_col in zip(self.label_cols, self.mask_cols):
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
        manifest_index = int(row["manifest_index"])
        x = self.signals[manifest_index].astype(np.float32)
        return (
            torch.as_tensor(x, dtype=torch.float32),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(self.m[idx], dtype=torch.float32),
            torch.as_tensor(self.features_z[idx], dtype=torch.float32),
            torch.as_tensor(self.feature_mask[idx], dtype=torch.float32),
            torch.as_tensor(self.teacher12_features[manifest_index], dtype=torch.float32),
            torch.as_tensor(self.teacher_lead_features[manifest_index], dtype=torch.float32),
            int(row["eid"]),
        )


class LeadStudent(nn.Module):
    def __init__(
        self,
        n_out: int,
        n_features: int,
        channels: int,
        token_dim: int,
        hidden: int,
        n_transformer_layers: int,
        n_heads: int,
        dropout: float,
    ):
        super().__init__()
        self.lead_encoder = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels * 2, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(channels * 2),
            nn.GELU(),
            nn.Conv1d(channels * 2, token_dim, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(token_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.lead_pos = nn.Parameter(torch.zeros(1, 12, token_dim))
        if n_transformer_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=token_dim,
                nhead=n_heads,
                dim_feedforward=hidden * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.lead_context = nn.TransformerEncoder(layer, num_layers=n_transformer_layers)
        else:
            self.lead_context = nn.Identity()
        self.pool_attn = nn.Sequential(nn.Linear(token_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.disease_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )
        self.feature_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_features),
        )
        self.lead_distill = nn.Linear(token_dim, 1024)
        self.global_distill = nn.Linear(token_dim, 1024)

    def forward(self, x):
        b, n_leads, t = x.shape
        z = self.lead_encoder(x.reshape(b * n_leads, 1, t)).squeeze(-1).reshape(b, n_leads, -1)
        lead_tokens = self.lead_context(z + self.lead_pos)
        w = torch.softmax(self.pool_attn(lead_tokens).squeeze(-1), dim=1)
        pooled = torch.einsum("bl,bld->bd", w, lead_tokens)
        return {
            "disease_logits": self.disease_head(pooled),
            "feature_pred": self.feature_head(pooled),
            "lead_proj": self.lead_distill(lead_tokens),
            "global_proj": self.global_distill(pooled),
        }


def make_loader(ds: StudentDataset, batch_size: int, train: bool, pos_frac: float, num_workers: int) -> DataLoader:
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


def make_pretrain_loader(ds: StudentDataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)


def disease_loss(logits, y, m, pos_weight):
    raw = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight.to(y.device))
    return (raw * m).sum() / m.sum().clamp_min(1.0)


def masked_huber(pred, target, mask):
    raw = nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=1.0)
    return (raw * mask).sum() / mask.sum().clamp_min(1.0)


def cosine_distill(pred, target):
    pred = nn.functional.normalize(pred.float(), dim=-1)
    target = nn.functional.normalize(target.float(), dim=-1)
    return 1.0 - (pred * target).sum(dim=-1).mean()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    eids, ys, ms, ps = [], [], [], []
    feat_losses, lead_losses, global_losses = [], [], []
    for x, y, m, feat, feat_mask, teacher12, teacher_lead, batch_eids in tqdm(loader, desc="predict", leave=False):
        out = model(x.to(device))
        prob = torch.sigmoid(out["disease_logits"]).cpu().numpy()
        ps.append(prob)
        ys.append(y.numpy())
        ms.append(m.numpy())
        eids.extend(batch_eids.tolist())
        feat_losses.append(float(masked_huber(out["feature_pred"], feat.to(device), feat_mask.to(device)).detach().cpu()))
        lead_losses.append(float(cosine_distill(out["lead_proj"], teacher_lead.to(device)).detach().cpu()))
        global_losses.append(float(cosine_distill(out["global_proj"], teacher12.to(device)).detach().cpu()))
    aux = {
        "feature_huber": float(np.mean(feat_losses)) if feat_losses else float("nan"),
        "lead_distill_cosine_loss": float(np.mean(lead_losses)) if lead_losses else float("nan"),
        "global_distill_cosine_loss": float(np.mean(global_losses)) if global_losses else float("nan"),
    }
    return np.asarray(eids), np.concatenate(ys), np.concatenate(ms), np.concatenate(ps), aux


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


def load_student_checkpoint(model: nn.Module, checkpoint_path: Path, load_disease_head: bool) -> dict:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_state = state["model"] if isinstance(state, dict) and "model" in state else state
    current = model.state_dict()
    compatible = {}
    for key, value in raw_state.items():
        if key.startswith("disease_head.") and not load_disease_head:
            continue
        if key in current and tuple(value.shape) == tuple(current[key].shape):
            compatible[key] = value
    missing = model.load_state_dict(compatible, strict=False)
    return {
        "checkpoint": str(checkpoint_path),
        "loaded_tensors": len(compatible),
        "missing_tensors": len(missing.missing_keys),
        "unexpected_tensors": len(missing.unexpected_keys),
        "load_disease_head": bool(load_disease_head),
    }


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_arg(args.device)
    spec = TASKS[args.task]

    df, signals, teacher12, teacher_leads, feat_cols, features_z, feature_mask = load_aligned_frame(args, spec)
    split = df[spec["split_col"]].to_numpy()
    split_indices = {name: np.where(split == name)[0] for name in ["train", "val", "test"]}
    datasets = {
        name: StudentDataset(df, spec, signals, teacher12, teacher_leads, features_z, feature_mask, idx)
        for name, idx in split_indices.items()
    }
    loaders = {
        "train": make_pretrain_loader(datasets["train"], args.batch_size, args.num_workers)
        if args.pretrain_only
        else make_loader(datasets["train"], args.batch_size, True, args.pos_frac, args.num_workers),
        "train_eval": make_loader(datasets["train"], args.batch_size, False, args.pos_frac, args.num_workers),
        "val": make_loader(datasets["val"], args.batch_size, False, args.pos_frac, args.num_workers),
        "test": make_loader(datasets["test"], args.batch_size, False, args.pos_frac, args.num_workers),
    }

    pos = datasets["train"].y * datasets["train"].m
    neg = (1.0 - datasets["train"].y) * datasets["train"].m
    pos_weight = torch.as_tensor(np.clip(neg.sum(0) / np.maximum(pos.sum(0), 1.0), 1.0, args.pos_weight_cap), dtype=torch.float32)
    model = LeadStudent(
        n_out=len(spec["names"]),
        n_features=len(feat_cols),
        channels=args.channels,
        token_dim=args.token_dim,
        hidden=args.hidden,
        n_transformer_layers=args.n_transformer_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
    ).to(device)
    init_info = None
    if args.init_checkpoint:
        init_info = load_student_checkpoint(model, ROOT / args.init_checkpoint, args.load_disease_head)
        print(json.dumps({"loaded_init_checkpoint": init_info}, indent=2), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    tag = args.out_tag or f"student_distill_{args.task}_c{args.channels}_d{args.token_dim}"
    out_dir = ROOT / "ecg-signal-modeling" / "outputs" / "models" / tag
    pred_dir = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
    metric_dir = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
    for path in [out_dir, pred_dir, metric_dir]:
        path.mkdir(parents=True, exist_ok=True)

    best_val = np.inf if args.pretrain_only else -np.inf
    bad = 0
    best_path = out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        rows = []
        for x, y, m, feat, feat_mask, teacher12_batch, teacher_lead_batch, _ in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
            opt.zero_grad(set_to_none=True)
            out = model(x.to(device))
            y = y.to(device)
            m = m.to(device)
            loss_disease = disease_loss(out["disease_logits"], y, m, pos_weight)
            loss_feature = masked_huber(out["feature_pred"], feat.to(device), feat_mask.to(device))
            loss_lead = cosine_distill(out["lead_proj"], teacher_lead_batch.to(device))
            loss_global = cosine_distill(out["global_proj"], teacher12_batch.to(device))
            loss_aux = args.lambda_feature * loss_feature + args.lambda_lead_distill * loss_lead + args.lambda_global_distill * loss_global
            loss = loss_aux if args.pretrain_only else loss_disease + loss_aux
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            rows.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "loss_disease": float(loss_disease.detach().cpu()),
                    "loss_feature": float(loss_feature.detach().cpu()),
                    "loss_lead_distill": float(loss_lead.detach().cpu()),
                    "loss_global_distill": float(loss_global.detach().cpu()),
                    "loss_aux_weighted": float(loss_aux.detach().cpu()),
                }
            )
        _, vy, vm, vp, vaux = predict(model, loaders["val"], device)
        val_metrics = metrics_for(spec["names"], vy, vm, vp, "val")
        train_loss = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        row = {"epoch": epoch, **train_loss, **val_metrics, **{f"val_{k}": v for k, v in vaux.items()}}
        append_csv(out_dir / "history.csv", row)
        if args.pretrain_only:
            score = (
                args.lambda_feature * vaux["feature_huber"]
                + args.lambda_lead_distill * vaux["lead_distill_cosine_loss"]
                + args.lambda_global_distill * vaux["global_distill_cosine_loss"]
            )
        elif args.select_metric == "auprc":
            vals = [v for k, v in val_metrics.items() if k.endswith("_auprc") and np.isfinite(v)]
            score = float(np.mean(vals)) if vals else float("nan")
        else:
            score = val_metrics["val_mean_auroc"]
        improved = score < best_val if args.pretrain_only else score > best_val
        if (not best_path.exists()) or (np.isfinite(score) and improved):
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
        "task": args.task,
        "model": "lead_cnn_student_distill",
        "best_val_selection_score": float(best_val),
        "selection_metric": "aux_weighted_loss" if args.pretrain_only else args.select_metric,
        "pretrain_only": bool(args.pretrain_only),
        "n_features": len(feat_cols),
        "lambda_feature": args.lambda_feature,
        "lambda_lead_distill": args.lambda_lead_distill,
        "lambda_global_distill": args.lambda_global_distill,
    }
    if init_info is not None:
        final_metrics["init_checkpoint"] = init_info
    for split_name, loader in [("train", loaders["train_eval"]), ("val", loaders["val"]), ("test", loaders["test"])]:
        eids, y, m, p, aux = predict(model, loader, device)
        final_metrics.update(metrics_for(spec["names"], y, m, p, split_name))
        final_metrics.update({f"{split_name}_{k}": v for k, v in aux.items()})
        for i, eid in enumerate(eids):
            row = {"eid": int(eid), "split": split_name}
            for j, name in enumerate(spec["names"]):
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
