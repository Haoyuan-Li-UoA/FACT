#!/usr/bin/env python3
"""Train a MICCAI-style HeartLang QRS-token multi-task ECG model.

The model keeps the HeartLang backbone frozen for the first prototype:

QRS/beat tokens -> frozen HeartLang token embeddings -> lead pooling ->
12-lead Transformer -> disease head plus 12 lead-feature heads and one
global-feature head.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from timm import create_model
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
HEARTLANG_ROOT = ROOT / "HeartLang"
sys.path.insert(0, str(HEARTLANG_ROOT))

import modeling_finetune  # noqa: F401,E402 - registers HeartLang_finetune_base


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
    p.add_argument("--task", choices=sorted(TASKS), default="af_prevalent")
    p.add_argument("--manifest", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--qrs-dir", default="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks")
    p.add_argument("--handcrafted", default="ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv")
    p.add_argument("--checkpoint", default="HeartLang/checkpoints/heartlang_base/checkpoint-200.pth")
    p.add_argument("--out-tag", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--model-dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--pos-weight-cap", type=float, default=100.0)
    p.add_argument("--alpha-lead", type=float, default=0.05)
    p.add_argument("--alpha-global", type=float, default=0.03)
    p.add_argument("--alpha-prior", type=float, default=0.02)
    p.add_argument("--prior-bias", type=float, default=0.5, help="Soft attention-logit bias strength. 0 disables it.")
    p.add_argument("--learn-lead-aux-weights", action="store_true")
    p.add_argument("--lead-aux-entropy", type=float, default=0.0)
    p.add_argument("--select-metric", choices=["auroc", "auprc"], default="auroc")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def safe_auc(y, pred, kind: str) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, pred) if kind == "roc" else average_precision_score(y, pred))


def load_backbone_checkpoint(model: nn.Module, checkpoint_path: Path) -> Tuple[int, int, int]:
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


def lead_feature_map(feat_cols: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, list[str]]]:
    per_lead_cols: dict[str, list[str]] = {}
    per_lead = []
    max_len = 0
    for lead in LEADS:
        idxs = [i for i, col in enumerate(feat_cols) if col.startswith(f"{lead}_")]
        per_lead.append(idxs)
        per_lead_cols[lead] = [feat_cols[i] for i in idxs]
        max_len = max(max_len, len(idxs))
    index = -np.ones((len(LEADS), max_len), dtype=np.int64)
    mask = np.zeros((len(LEADS), max_len), dtype=np.float32)
    for i, idxs in enumerate(per_lead):
        index[i, : len(idxs)] = idxs
        mask[i, : len(idxs)] = 1.0
    return index, mask, per_lead_cols


def global_feature_index(feat_cols: list[str]) -> np.ndarray:
    lead_cols = {col for lead in LEADS for col in feat_cols if col.startswith(f"{lead}_")}
    return np.asarray([i for i, col in enumerate(feat_cols) if col not in lead_cols], dtype=np.int64)


def lead_prior(task: str, eps: float = 1e-4) -> np.ndarray:
    if task.startswith("af"):
        weights = {
            "I": 0.04,
            "II": 0.24,
            "III": 0.06,
            "aVR": 0.03,
            "aVL": 0.03,
            "aVF": 0.06,
            "V1": 0.24,
            "V2": 0.09,
            "V3": 0.06,
            "V4": 0.05,
            "V5": 0.05,
            "V6": 0.05,
        }
    elif task.startswith("ihd"):
        weights = {
            "I": 0.08,
            "II": 0.10,
            "III": 0.09,
            "aVR": 0.04,
            "aVL": 0.08,
            "aVF": 0.09,
            "V1": 0.07,
            "V2": 0.08,
            "V3": 0.10,
            "V4": 0.10,
            "V5": 0.09,
            "V6": 0.08,
        }
    else:
        weights = {lead: 1.0 for lead in LEADS}
    prior = np.asarray([weights[lead] for lead in LEADS], dtype=np.float32)
    prior = np.maximum(prior, eps)
    prior = prior / prior.sum()
    return prior


def load_aligned(args: argparse.Namespace, spec: dict):
    manifest = pd.read_csv(ROOT / args.manifest).reset_index(names="manifest_index")
    qrs_dir = ROOT / args.qrs_dir
    qrs_eids = np.load(qrs_dir / "eids.npy", mmap_mode="r").astype(int)
    qrs_manifest_index = np.load(qrs_dir / "manifest_index.npy", mmap_mode="r").astype(int)
    qrs_index = pd.DataFrame(
        {"manifest_index": qrs_manifest_index, "eid": qrs_eids, "qrs_index": np.arange(len(qrs_eids), dtype=np.int64)}
    )
    df = manifest.merge(qrs_index, on=["manifest_index", "eid"], how="inner")
    df = df[df[spec["split_col"]].isin(["train", "val", "test"])].copy()

    hc = pd.read_csv(ROOT / args.handcrafted, low_memory=False)
    feat_cols = [c for c in hc.columns if c not in {"eid", "instance"}]
    if hc["eid"].duplicated().any():
        if "instance" in hc.columns:
            hc = hc.sort_values(["eid", "instance"], ascending=[True, False])
        hc = hc.drop_duplicates("eid", keep="first")
    df = df.merge(hc[["eid"] + feat_cols], on="eid", how="inner")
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
    df = df.reset_index(drop=True)
    return df, feat_cols, filled.astype(np.float32), finite.astype(np.float32), qrs_dir


class QRSMiccaiDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        spec: dict,
        qrs_dir: Path,
        features_z: np.ndarray,
        feature_mask: np.ndarray,
        lead_index: np.ndarray,
        lead_base_mask: np.ndarray,
        global_index: np.ndarray,
        row_indices: np.ndarray,
    ):
        self.df = df.iloc[row_indices].reset_index(drop=True)
        self.features_z = features_z[row_indices]
        self.feature_mask = feature_mask[row_indices]
        self.lead_index = lead_index
        self.lead_base_mask = lead_base_mask.astype(np.float32)
        self.global_index = global_index
        self.qrs = np.load(qrs_dir / "qrs_data.npy", mmap_mode="r")
        self.in_chans = np.load(qrs_dir / "qrs_in_chans.npy", mmap_mode="r")
        self.in_times = np.load(qrs_dir / "qrs_in_times.npy", mmap_mode="r")
        labels, masks = [], []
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
        qrs = np.array(self.qrs[qidx], copy=True)
        chans = np.array(self.in_chans[qidx], copy=True)
        times = np.array(self.in_times[qidx], copy=True)
        valid = ((chans > 0) & (np.abs(qrs).sum(axis=1) > 0)).astype(np.bool_)
        feat = self.features_z[idx]
        fmask = self.feature_mask[idx]
        lead_targets = np.zeros_like(self.lead_base_mask, dtype=np.float32)
        lead_masks = self.lead_base_mask.copy()
        for lead_i in range(len(LEADS)):
            valid_cols = self.lead_index[lead_i] >= 0
            cols = self.lead_index[lead_i, valid_cols]
            lead_targets[lead_i, valid_cols] = feat[cols]
            lead_masks[lead_i, valid_cols] *= fmask[cols]
        global_targets = feat[self.global_index]
        global_masks = fmask[self.global_index]
        return (
            torch.as_tensor(qrs, dtype=torch.float32),
            torch.as_tensor(chans, dtype=torch.long),
            torch.as_tensor(times, dtype=torch.long),
            torch.as_tensor(valid, dtype=torch.bool),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(self.m[idx], dtype=torch.float32),
            torch.as_tensor(lead_targets, dtype=torch.float32),
            torch.as_tensor(lead_masks, dtype=torch.float32),
            torch.as_tensor(global_targets, dtype=torch.float32),
            torch.as_tensor(global_masks, dtype=torch.float32),
            int(row["eid"]),
        )


class HeartLangMiccaiModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        n_out: int,
        lead_feature_dim: int,
        global_feature_dim: int,
        model_dim: int,
        hidden: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
        prior: np.ndarray,
        prior_bias: float,
        learn_lead_aux_weights: bool,
    ):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.prior_bias = float(prior_bias)
        self.register_buffer("lead_prior", torch.as_tensor(prior, dtype=torch.float32))
        self.token_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, model_dim), nn.GELU(), nn.Dropout(dropout))
        self.lead_pool_score = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, 1))
        self.missing_lead = nn.Parameter(torch.zeros(1, len(LEADS), model_dim))
        self.lead_embed = nn.Parameter(torch.zeros(1, len(LEADS), model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.lead_encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.query = nn.Parameter(torch.zeros(n_out, model_dim))
        self.query_k = nn.Linear(model_dim, model_dim, bias=False)
        self.query_v = nn.Linear(model_dim, model_dim, bias=False)
        self.disease_head = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))
        self.lead_heads = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, lead_feature_dim))
                for _ in LEADS
            ]
        )
        self.global_head = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, global_feature_dim))
        self.learn_lead_aux_weights = learn_lead_aux_weights
        self.lead_aux_logits = nn.Parameter(torch.zeros(len(LEADS))) if learn_lead_aux_weights else None
        nn.init.trunc_normal_(self.query, std=0.02)
        nn.init.trunc_normal_(self.lead_embed, std=0.02)

    def forward(self, qrs, in_chans, in_times, qrs_valid) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            all_tokens = self.backbone(qrs, in_chan_matrix=in_chans, in_time_matrix=in_times, return_all_tokens=True)
        qrs_tokens = self.token_proj(all_tokens[:, 1:])
        b = qrs_tokens.shape[0]
        lead_tokens = []
        lead_present = []
        pool_scores = self.lead_pool_score(qrs_tokens).squeeze(-1)
        for lead_i in range(len(LEADS)):
            lead_mask = qrs_valid & (in_chans == (lead_i + 1))
            lead_present.append(lead_mask.any(dim=1))
            scores = pool_scores.masked_fill(~lead_mask, torch.finfo(pool_scores.dtype).min)
            attn = torch.softmax(scores, dim=1)
            pooled = torch.einsum("bt,btd->bd", attn, qrs_tokens)
            fallback = self.missing_lead[:, lead_i].expand(b, -1)
            lead_tokens.append(torch.where(lead_mask.any(dim=1, keepdim=True), pooled, fallback))
        lead_tokens = torch.stack(lead_tokens, dim=1) + self.lead_embed
        lead_present = torch.stack(lead_present, dim=1)
        encoded = self.lead_encoder(lead_tokens)

        k = self.query_k(encoded)
        v = self.query_v(encoded)
        logits = torch.einsum("od,bld->bol", self.query, k) / math.sqrt(k.shape[-1])
        logits = logits.masked_fill(~lead_present[:, None, :], torch.finfo(logits.dtype).min)
        if self.prior_bias:
            logits = logits + self.prior_bias * torch.log(self.lead_prior.clamp_min(1e-6))[None, None, :]
        lead_attn = torch.softmax(logits, dim=-1)
        disease_ctx = torch.einsum("bol,bld->bod", lead_attn, v)
        disease_logits = self.disease_head(disease_ctx).diagonal(dim1=1, dim2=2)
        lead_pred = torch.stack([head(encoded[:, i]) for i, head in enumerate(self.lead_heads)], dim=1)
        global_pred = self.global_head(encoded.mean(dim=1))
        return {
            "disease_logits": disease_logits,
            "lead_feature_pred": lead_pred,
            "global_feature_pred": global_pred,
            "lead_attention": lead_attn,
            "lead_present": lead_present,
        }

    def lead_aux_weights(self, device: torch.device) -> torch.Tensor:
        if self.lead_aux_logits is None:
            return torch.full((len(LEADS),), 1.0 / len(LEADS), device=device)
        return torch.softmax(self.lead_aux_logits, dim=0)


def make_loader(ds: QRSMiccaiDataset, batch_size: int, train: bool, pos_frac: float, num_workers: int) -> DataLoader:
    if not train:
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    y = ds.y[:, 0]
    m = ds.m[:, 0]
    pos = (y == 1) & (m == 1)
    neg = (y == 0) & (m == 1)
    weights = np.ones(len(ds), dtype=np.float32)
    if pos.sum() > 0 and neg.sum() > 0:
        weights[pos] = pos_frac / pos.sum()
        weights[neg] = (1.0 - pos_frac) / neg.sum()
        weights[m == 0] = 0.0
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(ds), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)


def masked_bce(logits: torch.Tensor, y: torch.Tensor, m: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight.to(logits.device))
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def lead_huber_by_lead(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none") * mask
    denom = mask.sum(dim=(0, 2)).clamp_min(1.0)
    return loss.sum(dim=(0, 2)) / denom


def prior_kl(attn: torch.Tensor, prior: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    attn_mean = attn.mean(dim=1)
    prior_b = prior[None, :].expand_as(attn_mean)
    prior_b = prior_b * mask.float()
    prior_b = prior_b / prior_b.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return (prior_b * (torch.log(prior_b.clamp_min(1e-6)) - torch.log(attn_mean.clamp_min(1e-6)))).sum(dim=1).mean()


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ms, ps, eids = [], [], [], []
    aux_rows, attn_rows = [], []
    for qrs, chans, times, valid, y, m, lead_t, lead_m, global_t, global_m, eid in tqdm(loader, desc="predict", leave=False):
        out = model(qrs.to(device), chans.to(device), times.to(device), valid.to(device))
        ys.append(y.numpy())
        ms.append(m.numpy())
        ps.append(torch.sigmoid(out["disease_logits"]).cpu().numpy())
        eids.extend([int(x) for x in eid])
        lead_losses = lead_huber_by_lead(out["lead_feature_pred"], lead_t.to(device), lead_m.to(device))
        aux_rows.append(
            {
                "lead_feature_huber": float(lead_losses.mean().detach().cpu()),
                "global_feature_huber": float(masked_huber(out["global_feature_pred"], global_t.to(device), global_m.to(device)).detach().cpu()),
                "prior_kl": float(prior_kl(out["lead_attention"], model.lead_prior, out["lead_present"]).detach().cpu()),
            }
        )
        attn_rows.append(out["lead_attention"].mean(dim=(0, 1)).detach().cpu().numpy())
    aux = {k: float(np.mean([r[k] for r in aux_rows])) for k in aux_rows[0]} if aux_rows else {}
    attn = np.mean(np.stack(attn_rows), axis=0) if attn_rows else np.full(len(LEADS), np.nan)
    return eids, np.concatenate(ys), np.concatenate(ms), np.concatenate(ps), aux, attn


def metrics_for(names: list[str], y: np.ndarray, m: np.ndarray, pred: np.ndarray, prefix: str) -> dict:
    out = {}
    for i, name in enumerate(names):
        mask = m[:, i] > 0.5
        yy = y[mask, i]
        pp = pred[mask, i]
        out[f"{prefix}_{name}_n"] = int(mask.sum())
        out[f"{prefix}_{name}_pos"] = int(yy.sum())
        out[f"{prefix}_{name}_auroc"] = safe_auc(yy, pp, "roc")
        out[f"{prefix}_{name}_auprc"] = safe_auc(yy, pp, "pr")
    vals = [v for k, v in out.items() if k.endswith("_auroc") and np.isfinite(v)]
    prs = [v for k, v in out.items() if k.endswith("_auprc") and np.isfinite(v)]
    out[f"{prefix}_mean_auroc"] = float(np.mean(vals)) if vals else float("nan")
    out[f"{prefix}_mean_auprc"] = float(np.mean(prs)) if prs else float("nan")
    return out


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_arg(args.device)
    spec = TASKS[args.task]
    names = spec["names"]

    df, feat_cols, features_z, feature_mask, qrs_dir = load_aligned(args, spec)
    lead_index, lead_mask, lead_cols = lead_feature_map(feat_cols)
    global_index = global_feature_index(feat_cols)
    prior = lead_prior(args.task)

    split = df[spec["split_col"]].to_numpy()
    split_indices = {name: np.where(split == name)[0] for name in ["train", "val", "test"]}
    datasets = {
        name: QRSMiccaiDataset(df, spec, qrs_dir, features_z, feature_mask, lead_index, lead_mask, global_index, idx)
        for name, idx in split_indices.items()
    }
    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, True, args.pos_frac, args.num_workers),
        "train_eval": make_loader(datasets["train"], args.batch_size, False, args.pos_frac, args.num_workers),
        "val": make_loader(datasets["val"], args.batch_size, False, args.pos_frac, args.num_workers),
        "test": make_loader(datasets["test"], args.batch_size, False, args.pos_frac, args.num_workers),
    }

    pos = datasets["train"].y * datasets["train"].m
    neg = (1.0 - datasets["train"].y) * datasets["train"].m
    pos_weight = torch.as_tensor(np.clip(neg.sum(0) / np.maximum(pos.sum(0), 1.0), 1.0, args.pos_weight_cap), dtype=torch.float32)

    backbone_model = create_model("HeartLang_finetune_base", num_classes=1)
    loaded, missing, skipped = load_backbone_checkpoint(backbone_model, ROOT / args.checkpoint)
    model = HeartLangMiccaiModel(
        backbone=backbone_model.backbone,
        n_out=len(names),
        lead_feature_dim=lead_index.shape[1],
        global_feature_dim=len(global_index),
        model_dim=args.model_dim,
        hidden=args.hidden,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        prior=prior,
        prior_bias=args.prior_bias,
        learn_lead_aux_weights=args.learn_lead_aux_weights,
    ).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)

    tag = args.out_tag or f"heartlang_miccai_{args.task}_d{args.model_dim}_l{args.n_layers}"
    out_dir = ROOT / "ecg-signal-modeling" / "outputs" / "models" / tag
    pred_dir = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
    metric_dir = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
    for path in [out_dir, pred_dir, metric_dir]:
        path.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.csv"
    if history_path.exists():
        history_path.unlink()
    (out_dir / "feature_maps.json").write_text(
        json.dumps(
            {
                "leads": LEADS,
                "lead_feature_dim": int(lead_index.shape[1]),
                "lead_feature_cols": lead_cols,
                "global_feature_dim": int(len(global_index)),
                "global_feature_cols": [feat_cols[i] for i in global_index],
                "lead_prior": {lead: float(prior[i]) for i, lead in enumerate(LEADS)},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_val = -np.inf
    bad = 0
    best_path = out_dir / "best.pt"
    select_suffix = "_auprc" if args.select_metric == "auprc" else "_auroc"
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.backbone.eval()
        rows = []
        for qrs, chans, times, valid, y, m, lead_t, lead_m, global_t, global_m, _ in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
            opt.zero_grad(set_to_none=True)
            out = model(qrs.to(device), chans.to(device), times.to(device), valid.to(device))
            loss_disease = masked_bce(out["disease_logits"], y.to(device), m.to(device), pos_weight)
            lead_losses = lead_huber_by_lead(out["lead_feature_pred"], lead_t.to(device), lead_m.to(device))
            lead_weights = model.lead_aux_weights(device)
            loss_lead = (lead_weights * lead_losses).sum()
            loss_global = masked_huber(out["global_feature_pred"], global_t.to(device), global_m.to(device))
            loss_prior = prior_kl(out["lead_attention"], model.lead_prior, out["lead_present"])
            entropy = -(lead_weights * torch.log(lead_weights.clamp_min(1e-6))).sum()
            loss = (
                loss_disease
                + args.alpha_lead * loss_lead
                + args.alpha_global * loss_global
                + args.alpha_prior * loss_prior
                - args.lead_aux_entropy * entropy
            )
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            rows.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "loss_disease": float(loss_disease.detach().cpu()),
                    "loss_lead_feature": float(loss_lead.detach().cpu()),
                    "loss_global_feature": float(loss_global.detach().cpu()),
                    "loss_prior_kl": float(loss_prior.detach().cpu()),
                    "lead_aux_entropy": float(entropy.detach().cpu()),
                }
            )

        _, vy, vm, vp, vaux, vattn = predict(model, loaders["val"], device)
        val_metrics = metrics_for(names, vy, vm, vp, "val")
        train_loss = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        row = {"epoch": epoch, **train_loss, **val_metrics, **{f"val_{k}": v for k, v in vaux.items()}}
        row.update({f"val_attn_{lead}": float(vattn[i]) for i, lead in enumerate(LEADS)})
        append_csv(history_path, row)
        vals = [v for k, v in val_metrics.items() if k.endswith(select_suffix) and np.isfinite(v)]
        score = float(np.mean(vals)) if vals else float("nan")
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
    final_metrics = {
        "task": args.task,
        "arch": "heartlang_qrs_miccai_14head_prior",
        "backbone_checkpoint": str(ROOT / args.checkpoint),
        "loaded_tensors": int(loaded),
        "missing_after_partial_load": int(missing),
        "skipped_or_unexpected_tensors": int(skipped),
        "best_val_selection_score": best_val,
        "selection_metric": args.select_metric,
        "alpha_lead": args.alpha_lead,
        "alpha_global": args.alpha_global,
        "alpha_prior": args.alpha_prior,
        "prior_bias": args.prior_bias,
        "learn_lead_aux_weights": bool(args.learn_lead_aux_weights),
    }
    pred_frames = []
    attention_summary = {}
    for split_name in ["train_eval", "val", "test"]:
        eids, y, m, pred, aux, attn = predict(model, loaders[split_name], device)
        prefix = "train" if split_name == "train_eval" else split_name
        final_metrics.update(metrics_for(names, y, m, pred, prefix))
        final_metrics.update({f"{prefix}_{k}": v for k, v in aux.items()})
        attention_summary[prefix] = {lead: float(attn[i]) for i, lead in enumerate(LEADS)}
        frame = pd.DataFrame({"eid": eids, "split": prefix})
        for i, name in enumerate(names):
            frame[f"y_{name}"] = y[:, i]
            frame[f"mask_{name}"] = m[:, i]
            frame[f"pred_{name}"] = pred[:, i]
        pred_frames.append(frame)
    final_metrics["lead_prior"] = {lead: float(prior[i]) for i, lead in enumerate(LEADS)}
    final_metrics["lead_aux_weights"] = {lead: float(model.lead_aux_weights(device).detach().cpu()[i]) for i, lead in enumerate(LEADS)}
    final_metrics["attention_summary"] = attention_summary
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_dir / f"{tag}_predictions.csv", index=False)
    (metric_dir / f"{tag}_metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    (out_dir / "attention_summary.json").write_text(json.dumps(attention_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
