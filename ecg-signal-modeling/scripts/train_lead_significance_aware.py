#!/usr/bin/env python3
"""Train a lead-territory significance-aware ECGFounder token model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
TERRITORY4 = {
    "I": "lateral",
    "II": "inferior",
    "III": "inferior",
    "aVR": "avr",
    "aVL": "lateral",
    "aVF": "inferior",
    "V1": "anterior_septal",
    "V2": "anterior_septal",
    "V3": "anterior_septal",
    "V4": "anterior_septal",
    "V5": "lateral",
    "V6": "lateral",
}
TERRITORIES = ["inferior", "lateral", "anterior_septal", "avr"]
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
    p.add_argument("--handcrafted", default="ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv")
    p.add_argument("--lead-cache", default="ecg-signal-modeling/outputs/features/ecgfounder_1lead_by12_ukb_signal_tasks.npz")
    p.add_argument("--global-cache", default="ecg-signal-modeling/outputs/features/ecgfounder_12lead_ukb_signal_tasks.npz")
    p.add_argument("--out-tag", default="")
    p.add_argument("--lead-subset", default="all", help="Comma-separated lead names to use as tokens, e.g. II or II,V1. Default: all 12 leads.")
    p.add_argument(
        "--feature-scope",
        choices=["all", "selected_leads", "af_lead2"],
        default="all",
        help="Auxiliary handcrafted-feature target scope. af_lead2 keeps selected-lead targets plus rhythm/RR/global interval targets.",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--token-dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--use-territory-embedding", action="store_true", help="Add territory embeddings to inputs. Off by default to avoid leaking the auxiliary label.")
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--pos-weight-cap", type=float, default=100.0)
    p.add_argument("--alpha-territory", type=float, default=0.2)
    p.add_argument("--alpha-lead-feature", type=float, default=0.05)
    p.add_argument("--alpha-global-feature", type=float, default=0.02)
    p.add_argument("--alpha-global-distill", type=float, default=0.05)
    p.add_argument("--select-metric", choices=["auroc", "auprc"], default="auroc")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-embeddings", action="store_true", help="After training, save test-set lead token embeddings + attention weights for UMAP/analysis.")
    p.add_argument("--eval-only", action="store_true", help="Skip training: load existing best.pt from out-tag dir and run evaluation + optional embedding export.")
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


def parse_lead_subset(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(LEADS)
    leads = [x.strip() for x in value.split(",") if x.strip()]
    bad = [x for x in leads if x not in LEADS]
    if bad:
        raise ValueError(f"Unknown lead(s) in --lead-subset: {bad}. Expected one or more of {LEADS}.")
    if not leads:
        raise ValueError("--lead-subset must be 'all' or at least one lead name.")
    return leads


def lead_feature_map(feat_cols: list[str], leads: list[str]) -> tuple[list[list[int]], np.ndarray]:
    per_lead = []
    max_len = 0
    for lead in leads:
        idxs = [i for i, col in enumerate(feat_cols) if col.startswith(f"{lead}_")]
        per_lead.append(idxs)
        max_len = max(max_len, len(idxs))
    index = -np.ones((len(leads), max_len), dtype=np.int64)
    mask = np.zeros((len(leads), max_len), dtype=np.float32)
    for i, idxs in enumerate(per_lead):
        index[i, : len(idxs)] = idxs
        mask[i, : len(idxs)] = 1.0
    return per_lead, np.stack([index, mask.astype(np.int64)], axis=0)


def global_feature_indices(feat_cols: list[str], selected_leads: list[str], scope: str) -> np.ndarray:
    all_lead_feature_cols = {col for lead in LEADS for col in feat_cols if col.startswith(f"{lead}_")}
    selected_lead_feature_cols = {col for lead in selected_leads for col in feat_cols if col.startswith(f"{lead}_")}
    if scope == "all":
        cols = [i for i, col in enumerate(feat_cols) if col not in all_lead_feature_cols]
    elif scope == "selected_leads":
        cols = [i for i, col in enumerate(feat_cols) if col in selected_lead_feature_cols]
    elif scope == "af_lead2":
        names = {
            "global_PR_s",
            "global_QRS_s",
            "global_QT_s",
            "global_RR_s",
            "global_QTc_Bazett",
            "global_QTc_Fridericia",
            "global_QTc_Framingham",
            "qc_baseline_rms",
            "qc_noise_rms",
            "qc_clip_fraction",
            "qc_lead_signal_std",
        }
        cols = [
            i
            for i, col in enumerate(feat_cols)
            if col.startswith("rhythm_") or col in names
        ]
    else:
        raise ValueError(f"Unsupported feature scope: {scope}")
    return np.asarray(cols, dtype=np.int64)


def load_aligned(args: argparse.Namespace, spec: dict):
    df = pd.read_csv(ROOT / args.manifest)
    df["manifest_index"] = np.arange(len(df), dtype=np.int64)
    df = df[df[spec["split_col"]].isin(["train", "val", "test"])].copy()

    hc = pd.read_csv(ROOT / args.handcrafted, low_memory=False)
    feat_cols = [c for c in hc.columns if c not in {"eid", "instance"}]
    if hc["eid"].duplicated().any():
        if "instance" in hc.columns:
            hc = hc.sort_values(["eid", "instance"], ascending=[True, False])
        hc = hc.drop_duplicates("eid", keep="first")
    df = df.merge(hc[["eid"] + feat_cols], on="eid", how="inner")

    lead_cache = np.load(ROOT / args.lead_cache)
    global_cache = np.load(ROOT / args.global_cache)
    if len(lead_cache["eids"]) != len(global_cache["eids"]):
        raise ValueError("ECGFounder lead and global caches must have the same manifest length.")

    idx = df["manifest_index"].to_numpy(np.int64)
    if not np.array_equal(lead_cache["eids"][idx].astype(int), df["eid"].to_numpy(int)):
        raise ValueError("Lead ECGFounder cache is not aligned to manifest row order.")
    if not np.array_equal(global_cache["eids"][idx].astype(int), df["eid"].to_numpy(int)):
        raise ValueError("Global ECGFounder cache is not aligned to manifest row order.")
    cache_leads = [str(x) for x in lead_cache["lead_names"].tolist()]
    if cache_leads != LEADS:
        raise ValueError(f"Unexpected lead order: {cache_leads}")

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
    return df, feat_cols, filled.astype(np.float32), finite.astype(np.float32), lead_cache, global_cache


class LeadTokenDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        spec: dict,
        features_z: np.ndarray,
        feature_mask: np.ndarray,
        lead_cache,
        global_cache,
        lead_feature_index: np.ndarray,
        lead_feature_mask: np.ndarray,
        global_feature_index: np.ndarray,
        lead_cache_indices: np.ndarray,
        selected_leads: list[str],
        row_indices: np.ndarray,
    ):
        self.df = df.iloc[row_indices].reset_index(drop=True)
        self.features_z = features_z[row_indices]
        self.feature_mask = feature_mask[row_indices]
        self.lead_features = lead_cache["lead_features"]
        self.global_teacher = global_cache["features"]
        self.lead_feature_index = lead_feature_index
        self.lead_feature_mask = lead_feature_mask.astype(np.float32)
        self.global_feature_index = global_feature_index
        self.lead_cache_indices = lead_cache_indices
        self.selected_leads = selected_leads
        self.territory = np.asarray([TERRITORIES.index(TERRITORY4[lead]) for lead in selected_leads], dtype=np.int64)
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
        manifest_index = int(self.df.iloc[idx]["manifest_index"])
        feat = self.features_z[idx]
        fmask = self.feature_mask[idx]
        lead_targets = np.zeros_like(self.lead_feature_mask, dtype=np.float32)
        lead_masks = self.lead_feature_mask.copy()
        for lead_i in range(len(self.selected_leads)):
            valid = self.lead_feature_index[lead_i] >= 0
            cols = self.lead_feature_index[lead_i, valid]
            lead_targets[lead_i, valid] = feat[cols]
            lead_masks[lead_i, valid] *= fmask[cols]
        global_targets = feat[self.global_feature_index]
        global_masks = fmask[self.global_feature_index]
        return (
            torch.as_tensor(self.lead_features[manifest_index, self.lead_cache_indices], dtype=torch.float32),
            torch.as_tensor(self.global_teacher[manifest_index], dtype=torch.float32),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(self.m[idx], dtype=torch.float32),
            torch.as_tensor(self.territory, dtype=torch.long),
            torch.as_tensor(lead_targets, dtype=torch.float32),
            torch.as_tensor(lead_masks, dtype=torch.float32),
            torch.as_tensor(global_targets, dtype=torch.float32),
            torch.as_tensor(global_masks, dtype=torch.float32),
            int(self.df.iloc[idx]["eid"]),
        )


class LeadSignificanceTransformer(nn.Module):
    def __init__(
        self,
        n_out: int,
        lead_feature_dim: int,
        global_feature_dim: int,
        token_dim: int,
        hidden: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
        use_territory_embedding: bool,
        n_leads: int,
    ):
        super().__init__()
        self.use_territory_embedding = use_territory_embedding
        self.input_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, token_dim))
        self.lead_embed = nn.Parameter(torch.zeros(1, n_leads, token_dim))
        self.territory_embed = nn.Embedding(len(TERRITORIES), token_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.disease_head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))
        self.territory_head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, len(TERRITORIES)))
        self.lead_feature_head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, lead_feature_dim))
        self.global_feature_head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, global_feature_dim))
        self.global_distill = nn.Linear(token_dim, 1024)

    def _encode(self, lead_x: torch.Tensor, territory_ids: torch.Tensor):
        b = lead_x.shape[0]
        token = self.input_proj(lead_x)
        token = token + self.lead_embed
        if self.use_territory_embedding:
            territory_emb = self.territory_embed(territory_ids)
            if territory_emb.ndim == 2:
                territory_emb = territory_emb.unsqueeze(0)
            token = token + territory_emb
        return torch.cat([self.cls.expand(b, -1, -1), token], dim=1)

    def forward(self, lead_x: torch.Tensor, territory_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        seq = self._encode(lead_x, territory_ids)
        seq = self.encoder(seq)
        cls = seq[:, 0]
        lead_tokens = seq[:, 1:]
        return {
            "disease_logits": self.disease_head(cls),
            "territory_logits": self.territory_head(lead_tokens),
            "lead_feature_pred": self.lead_feature_head(lead_tokens),
            "global_feature_pred": self.global_feature_head(cls),
            "global_proj": self.global_distill(cls),
            "lead_tokens": lead_tokens,
            "cls": cls,
        }

    def forward_with_attention(self, lead_x: torch.Tensor, territory_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Like forward() but also extracts averaged attention from the last encoder layer.

        Returns attention_weights of shape [B, n_tokens+1, n_tokens+1] (CLS + 12 lead tokens).
        The [0, 1:] slice gives CLS-to-lead attention weights.
        Only correct for post-norm TransformerEncoderLayer (norm_first=False, the default).
        """
        seq = self._encode(lead_x, territory_ids)
        for layer in self.encoder.layers[:-1]:
            seq = layer(seq)
        last = self.encoder.layers[-1]
        attn_out, attn_weights = last.self_attn(seq, seq, seq, need_weights=True, average_attn_weights=True)
        seq = last.norm1(seq + last.dropout1(attn_out))
        ff = last.linear2(last.dropout(last.activation(last.linear1(seq))))
        seq = last.norm2(seq + last.dropout2(ff))
        cls = seq[:, 0]
        lead_tokens = seq[:, 1:]
        return {
            "disease_logits": self.disease_head(cls),
            "territory_logits": self.territory_head(lead_tokens),
            "lead_feature_pred": self.lead_feature_head(lead_tokens),
            "global_feature_pred": self.global_feature_head(cls),
            "global_proj": self.global_distill(cls),
            "lead_tokens": lead_tokens,
            "cls": cls,
            "attention_weights": attn_weights,  # [B, n_tokens+1, n_tokens+1]
        }


def masked_bce(logits: torch.Tensor, y: torch.Tensor, m: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight.to(logits.device))
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def cosine_distill(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(pred.float(), target.float(), dim=-1).mean()


def make_loader(ds: LeadTokenDataset, batch_size: int, train: bool, pos_frac: float, num_workers: int) -> DataLoader:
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
    sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ms, ps, eids = [], [], [], []
    aux_rows = []
    for lead_x, teacher_g, y, m, territory, lead_t, lead_m, global_t, global_m, eid in tqdm(loader, desc="predict", leave=False):
        lead_x = lead_x.to(device)
        territory = territory.to(device)
        out = model(lead_x, territory)
        ys.append(y.numpy())
        ms.append(m.numpy())
        ps.append(torch.sigmoid(out["disease_logits"]).cpu().numpy())
        eids.extend([int(x) for x in eid])
        aux_rows.append(
            {
                "territory_ce": float(F.cross_entropy(out["territory_logits"].reshape(-1, len(TERRITORIES)), territory.reshape(-1).to(device)).detach().cpu()),
                "lead_feature_huber": float(masked_huber(out["lead_feature_pred"], lead_t.to(device), lead_m.to(device)).detach().cpu()),
                "global_feature_huber": float(masked_huber(out["global_feature_pred"], global_t.to(device), global_m.to(device)).detach().cpu()),
                "global_distill_cosine_loss": float(cosine_distill(out["global_proj"], teacher_g.to(device)).detach().cpu()),
            }
        )
    aux = {k: float(np.mean([r[k] for r in aux_rows])) for k in aux_rows[0]} if aux_rows else {}
    return eids, np.concatenate(ys), np.concatenate(ms), np.concatenate(ps), aux


@torch.no_grad()
def collect_embeddings(model: LeadSignificanceTransformer, loader: DataLoader, device: torch.device) -> dict:
    """Collect lead token embeddings + CLS + attention weights for UMAP and group analysis."""
    model.eval()
    all_cls, all_lead_tokens, all_attn, all_y, all_m, all_eids = [], [], [], [], [], []
    for lead_x, _, y, m, territory, _, _, _, _, eid in tqdm(loader, desc="collect embeddings", leave=False):
        out = model.forward_with_attention(lead_x.to(device), territory.to(device))
        all_cls.append(out["cls"].cpu().numpy().astype(np.float32))
        all_lead_tokens.append(out["lead_tokens"].cpu().numpy().astype(np.float32))
        all_attn.append(out["attention_weights"].cpu().numpy().astype(np.float32))
        all_y.append(y.numpy())
        all_m.append(m.numpy())
        all_eids.extend([int(x) for x in eid])
    return {
        "cls": np.concatenate(all_cls),              # [N, d]
        "lead_tokens": np.concatenate(all_lead_tokens),  # [N, 12, d]
        "attention": np.concatenate(all_attn),        # [N, n_tokens+1, n_tokens+1]
        "y": np.concatenate(all_y),                   # [N, tasks]
        "m": np.concatenate(all_m),                   # [N, tasks]
        "eids": np.array(all_eids, dtype=np.int64),
    }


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
    out[f"{prefix}_mean_auroc"] = float(np.mean(vals)) if vals else float("nan")
    return out


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_arg(args.device)
    spec = TASKS[args.task]
    selected_leads = parse_lead_subset(args.lead_subset)

    df, feat_cols, features_z, feature_mask, lead_cache, global_cache = load_aligned(args, spec)
    cache_leads = [str(x) for x in lead_cache["lead_names"].tolist()]
    lead_cache_indices = np.asarray([cache_leads.index(lead) for lead in selected_leads], dtype=np.int64)
    _, lead_map = lead_feature_map(feat_cols, selected_leads)
    lead_feature_index = lead_map[0]
    lead_feature_mask = lead_map[1].astype(np.float32)
    global_feature_index = global_feature_indices(feat_cols, selected_leads, args.feature_scope)

    split = df[spec["split_col"]].to_numpy()
    split_indices = {name: np.where(split == name)[0] for name in ["train", "val", "test"]}
    datasets = {
        name: LeadTokenDataset(
            df,
            spec,
            features_z,
            feature_mask,
            lead_cache,
            global_cache,
            lead_feature_index,
            lead_feature_mask,
            global_feature_index,
            lead_cache_indices,
            selected_leads,
            idx,
        )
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
    model = LeadSignificanceTransformer(
        n_out=len(spec["names"]),
        lead_feature_dim=lead_feature_index.shape[1],
        global_feature_dim=len(global_feature_index),
        token_dim=args.token_dim,
        hidden=args.hidden,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        use_territory_embedding=args.use_territory_embedding,
        n_leads=len(selected_leads),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    tag = args.out_tag or f"lead_sigaware_{args.task}_d{args.token_dim}"
    out_dir = ROOT / "ecg-signal-modeling" / "outputs" / "models" / tag
    pred_dir = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
    metric_dir = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
    for path in [out_dir, pred_dir, metric_dir]:
        path.mkdir(parents=True, exist_ok=True)
    with (out_dir / "feature_maps.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "leads": selected_leads,
                "all_leads": LEADS,
                "territories": TERRITORIES,
                "lead_territory": {lead: TERRITORY4[lead] for lead in selected_leads},
                "feature_scope": args.feature_scope,
                "lead_feature_dim": int(lead_feature_index.shape[1]),
                "global_feature_dim": int(len(global_feature_index)),
                "lead_feature_counts": {lead: int((lead_feature_index[i] >= 0).sum()) for i, lead in enumerate(selected_leads)},
                "lead_feature_cols": {
                    lead: [feat_cols[j] for j in lead_feature_index[i] if j >= 0]
                    for i, lead in enumerate(selected_leads)
                },
                "global_feature_cols": [feat_cols[i] for i in global_feature_index],
            },
            f,
            indent=2,
        )

    best_val = -np.inf
    bad = 0
    best_path = out_dir / "best.pt"

    if args.eval_only:
        if not best_path.exists():
            raise FileNotFoundError(f"--eval-only requires existing {best_path}")
        print(f"eval-only: loading {best_path}", flush=True)
    else:
        for epoch in range(1, args.epochs + 1):
            model.train()
            rows = []
            for lead_x, teacher_g, y, m, territory, lead_t, lead_m, global_t, global_m, _ in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
                opt.zero_grad(set_to_none=True)
                out = model(lead_x.to(device), territory.to(device))
                loss_disease = masked_bce(out["disease_logits"], y.to(device), m.to(device), pos_weight)
                loss_territory = F.cross_entropy(out["territory_logits"].reshape(-1, len(TERRITORIES)), territory.reshape(-1).to(device))
                loss_lead_feature = masked_huber(out["lead_feature_pred"], lead_t.to(device), lead_m.to(device))
                loss_global_feature = masked_huber(out["global_feature_pred"], global_t.to(device), global_m.to(device))
                loss_global_distill = cosine_distill(out["global_proj"], teacher_g.to(device))
                loss_aux = (
                    args.alpha_territory * loss_territory
                    + args.alpha_lead_feature * loss_lead_feature
                    + args.alpha_global_feature * loss_global_feature
                    + args.alpha_global_distill * loss_global_distill
                )
                loss = loss_disease + loss_aux
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                rows.append(
                    {
                        "loss": float(loss.detach().cpu()),
                        "loss_disease": float(loss_disease.detach().cpu()),
                        "loss_territory": float(loss_territory.detach().cpu()),
                        "loss_lead_feature": float(loss_lead_feature.detach().cpu()),
                        "loss_global_feature": float(loss_global_feature.detach().cpu()),
                        "loss_global_distill": float(loss_global_distill.detach().cpu()),
                        "loss_aux_weighted": float(loss_aux.detach().cpu()),
                    }
                )

            _, vy, vm, vp, vaux = predict(model, loaders["val"], device)
            val_metrics = metrics_for(spec["names"], vy, vm, vp, "val")
            train_loss = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            row = {"epoch": epoch, **train_loss, **val_metrics, **{f"val_{k}": v for k, v in vaux.items()}}
            append_csv(out_dir / "history.csv", row)
            if args.select_metric == "auprc":
                vals = [v for k, v in val_metrics.items() if k.endswith("_auprc") and np.isfinite(v)]
                score = float(np.mean(vals)) if vals else float("nan")
            else:
                score = val_metrics["val_mean_auroc"]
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
    if args.eval_only:
        best_val = float(np.mean([v for k, v in state.get("val_metrics", {}).items() if k.endswith("_auroc") and np.isfinite(v)]) if state.get("val_metrics") else float("nan"))
    all_metrics = {
        "task": args.task,
        "model": "lead_territory_significance_aware_transformer",
        "best_val_selection_score": best_val,
        "selection_metric": args.select_metric,
        "n_features": len(feat_cols),
        "lead_feature_dim": int(lead_feature_index.shape[1]),
        "global_feature_dim": int(len(global_feature_index)),
        "lead_subset": selected_leads,
        "feature_scope": args.feature_scope,
        "alpha_territory": args.alpha_territory,
        "alpha_lead_feature": args.alpha_lead_feature,
        "alpha_global_feature": args.alpha_global_feature,
        "alpha_global_distill": args.alpha_global_distill,
        "use_territory_embedding": bool(args.use_territory_embedding),
    }
    pred_frames = []
    for split_name in ["train_eval", "val", "test"]:
        eids, y, m, pred, aux = predict(model, loaders[split_name], device)
        prefix = "train" if split_name == "train_eval" else split_name
        all_metrics.update(metrics_for(spec["names"], y, m, pred, prefix))
        all_metrics.update({f"{prefix}_{k}": v for k, v in aux.items()})
        frame = pd.DataFrame({"eid": eids, "split": prefix})
        for i, name in enumerate(spec["names"]):
            frame[f"y_{name}"] = y[:, i]
            frame[f"mask_{name}"] = m[:, i]
            frame[f"pred_{name}"] = pred[:, i]
        pred_frames.append(frame)
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_dir / f"{tag}_predictions.csv", index=False)
    with (metric_dir / f"{tag}_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(json.dumps(all_metrics, indent=2), flush=True)

    if args.export_embeddings:
        emb = collect_embeddings(model, loaders["test"], device)
        emb["task_names"] = np.array(spec["names"])
        emb["lead_names"] = np.array(selected_leads)
        emb["territory_per_lead"] = np.array([TERRITORY4[l] for l in selected_leads])
        np.savez_compressed(out_dir / "test_embeddings.npz", **emb)
        print(f"Embeddings saved to {out_dir / 'test_embeddings.npz'}", flush=True)


if __name__ == "__main__":
    main()
