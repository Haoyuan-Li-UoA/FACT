#!/usr/bin/env python3
"""Diagnostic baselines to find the bottleneck in the sigaware pipeline.

Three modes:
  feat_mlp     — 385 handcrafted features → MLP   (no ECGFounder at all)
  global_feat  — ECGFounder global [1024] + features [385] → MLP
  cls_feat     — Transformer CLS [256] + features [385] direct → MLP head

Run all 6 experiments (3 modes × 2 tasks) to locate where the gain saturates.
"""
from __future__ import annotations

import argparse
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

TASKS = {
    "af_prevalent":  {"split_col": "split",         "labels": ["AF"],           "masks": [None],                    "names": ["AF_prevalent"]},
    "ihd_prevalent": {"split_col": "split",         "labels": ["IHD"],          "masks": [None],                    "names": ["IHD_prevalent"]},
    "af_5y":         {"split_col": "split",         "labels": ["AF_5y"],        "masks": ["eligible_AF_5y"],        "names": ["AF_5y_incident"]},
    "ihd_5y":        {"split_col": "split",         "labels": ["IHD_5y"],       "masks": ["eligible_IHD_5y"],       "names": ["IHD_5y_incident"]},
}

MODES = ["feat_mlp", "global_feat", "cls_feat", "full_fusion"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task",   choices=sorted(TASKS), required=True)
    p.add_argument("--mode",   choices=MODES, required=True)
    p.add_argument("--out-tag", default="",
                   help="Override output directory/metric file tag. Default: diag_{mode}_{task}.")
    p.add_argument("--eval-only", action="store_true",
                   help="Skip training: load existing best.pt and run eval + save predictions.")
    p.add_argument("--manifest",    default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--handcrafted", default="ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv")
    p.add_argument("--lead-cache",  default="ecg-signal-modeling/outputs/features/ecgfounder_1lead_by12_ukb_signal_tasks.npz")
    p.add_argument("--global-cache",default="ecg-signal-modeling/outputs/features/ecgfounder_12lead_ukb_signal_tasks.npz")
    p.add_argument("--device",      default="auto")
    p.add_argument("--batch-size",  type=int,   default=512)
    p.add_argument("--epochs",      type=int,   default=20)
    p.add_argument("--patience",    type=int,   default=5)
    p.add_argument("--lr",          type=float, default=3e-4)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--token-dim",   type=int,   default=256)
    p.add_argument("--hidden",      type=int,   default=256)
    p.add_argument("--n-layers",    type=int,   default=2)
    p.add_argument("--n-heads",     type=int,   default=4)
    p.add_argument("--dropout",     type=float, default=0.2)
    p.add_argument("--pos-frac",    type=float, default=0.25)
    p.add_argument("--pos-weight-cap", type=float, default=100.0)
    p.add_argument("--num-workers", type=int,   default=0)
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


# ─── Data ────────────────────────────────────────────────────────────────────

def load_data(args: argparse.Namespace, spec: dict):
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

    lead_cache   = np.load(ROOT / args.lead_cache)
    global_cache = np.load(ROOT / args.global_cache)
    idx = df["manifest_index"].to_numpy(np.int64)

    train_mask = df[spec["split_col"]].to_numpy() == "train"
    raw_feat = df[feat_cols].to_numpy(np.float32)
    finite   = np.isfinite(raw_feat)
    med = np.where(np.isfinite(np.nanmedian(np.where(finite, raw_feat, np.nan)[train_mask], axis=0)),
                   np.nanmedian(np.where(finite, raw_feat, np.nan)[train_mask], axis=0), 0.0).astype(np.float32)
    filled = np.where(finite, raw_feat, med)
    scaler = StandardScaler()
    filled[train_mask]  = scaler.fit_transform(filled[train_mask])
    filled[~train_mask] = scaler.transform(filled[~train_mask])

    df = df.reset_index(drop=True)
    return df, feat_cols, filled.astype(np.float32), lead_cache, global_cache, idx


class DiagDataset(Dataset):
    def __init__(self, df, spec, features_z, lead_cache, global_cache, cache_idx, row_indices):
        self.df        = df.iloc[row_indices].reset_index(drop=True)
        self.feat      = features_z[row_indices]                             # [N, F]
        mid            = cache_idx[row_indices]
        self.lead_x    = lead_cache["lead_features"][mid]                    # [N, 12, 1024]
        self.global_x  = global_cache["features"][mid]                       # [N, 1024]

        labels, masks = [], []
        for lc, mc in zip(spec["labels"], spec["masks"]):
            labels.append(pd.to_numeric(self.df[lc], errors="coerce").fillna(0).to_numpy(np.float32))
            masks.append(np.ones(len(self.df), np.float32) if mc is None
                         else pd.to_numeric(self.df[mc], errors="coerce").fillna(0).to_numpy(np.float32))
        self.y = np.stack(labels, axis=1)
        self.m = np.stack(masks,  axis=1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return (
            torch.as_tensor(self.feat[i],     dtype=torch.float32),
            torch.as_tensor(self.lead_x[i],   dtype=torch.float32),
            torch.as_tensor(self.global_x[i], dtype=torch.float32),
            torch.as_tensor(self.y[i],        dtype=torch.float32),
            torch.as_tensor(self.m[i],        dtype=torch.float32),
            int(self.df.iloc[i]["eid"]),
        )


def make_loader(ds, batch_size, train, pos_frac, num_workers):
    if not train:
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
    y, m = ds.y[:, 0], ds.m[:, 0]
    pos, neg = (y == 1) & (m == 1), (y == 0) & (m == 1)
    w = np.ones(len(ds), dtype=np.float32)
    if pos.sum() > 0 and neg.sum() > 0:
        w[pos] = pos_frac / pos.sum()
        w[neg] = (1 - pos_frac) / neg.sum()
        w[m == 0] = 0.0
    return DataLoader(ds, batch_size=batch_size,
                      sampler=WeightedRandomSampler(w, len(ds), replacement=True),
                      num_workers=num_workers, pin_memory=True)


# ─── Models ──────────────────────────────────────────────────────────────────


def _mlp(in_dim, hidden, n_out, dropout):
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, n_out),
    )


class FeatMLP(nn.Module):
    def __init__(self, feat_dim, n_out, hidden=256, dropout=0.2):
        super().__init__()
        self.net = _mlp(feat_dim, hidden, n_out, dropout)

    def forward(self, feat, lead_x, global_x):
        return self.net(feat)


class GlobalFeatMLP(nn.Module):
    def __init__(self, feat_dim, n_out, hidden=256, dropout=0.2):
        super().__init__()
        self.net = _mlp(1024 + feat_dim, hidden, n_out, dropout)

    def forward(self, feat, lead_x, global_x):
        return self.net(torch.cat([global_x, feat], dim=-1))


class CLSFeatTransformer(nn.Module):
    def __init__(self, feat_dim, n_out, token_dim=256, hidden=256,
                 n_layers=2, n_heads=4, dropout=0.2, n_leads=12):
        super().__init__()
        self.input_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, token_dim))
        self.lead_embed = nn.Parameter(torch.zeros(1, n_leads, token_dim))
        self.cls        = nn.Parameter(torch.zeros(1, 1, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=hidden * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = _mlp(token_dim + feat_dim, hidden, n_out, dropout)

    def forward(self, feat, lead_x, global_x):
        b = lead_x.shape[0]
        token = self.input_proj(lead_x) + self.lead_embed
        seq   = torch.cat([self.cls.expand(b, -1, -1), token], dim=1)
        seq   = self.encoder(seq)
        cls   = seq[:, 0]
        return self.head(torch.cat([cls, feat], dim=-1))


class FullFusionModel(nn.Module):
    """Transformer CLS [256] + ECGFounder global [1024] + features [385] → MLP.

    This is the "kitchen sink" direct fusion: all three information sources
    concatenated and fed directly to the classification head, no distillation.
    """
    def __init__(self, feat_dim, n_out, token_dim=256, hidden=256,
                 n_layers=2, n_heads=4, dropout=0.2, n_leads=12):
        super().__init__()
        self.input_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, token_dim))
        self.lead_embed = nn.Parameter(torch.zeros(1, n_leads, token_dim))
        self.cls        = nn.Parameter(torch.zeros(1, 1, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=hidden * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder    = nn.TransformerEncoder(layer, num_layers=n_layers)
        # Project global 1024→256 before concat to keep head input manageable
        self.global_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, token_dim))
        concat_dim = token_dim + token_dim + feat_dim  # 256 + 256 + 385 = 897
        self.head = nn.Sequential(
            nn.LayerNorm(concat_dim),
            nn.Linear(concat_dim, hidden * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),     nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def forward(self, feat, lead_x, global_x):
        b = lead_x.shape[0]
        token = self.input_proj(lead_x) + self.lead_embed
        seq   = torch.cat([self.cls.expand(b, -1, -1), token], dim=1)
        seq   = self.encoder(seq)
        cls   = seq[:, 0]
        gp    = self.global_proj(global_x)
        return self.head(torch.cat([cls, gp, feat], dim=-1))


def build_model(mode, feat_dim, n_out, args):
    if mode == "feat_mlp":
        return FeatMLP(feat_dim, n_out, args.hidden, args.dropout)
    if mode == "global_feat":
        return GlobalFeatMLP(feat_dim, n_out, args.hidden, args.dropout)
    if mode == "cls_feat":
        return CLSFeatTransformer(feat_dim, n_out, args.token_dim, args.hidden,
                                  args.n_layers, args.n_heads, args.dropout)
    if mode == "full_fusion":
        return FullFusionModel(feat_dim, n_out, args.token_dim, args.hidden,
                               args.n_layers, args.n_heads, args.dropout)
    raise ValueError(mode)


# ─── Training helpers ─────────────────────────────────────────────────────────

def safe_auc(y, pred, kind):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, pred) if kind == "roc" else average_precision_score(y, pred))


def masked_bce(logits, y, m, pos_weight):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none",
                                               pos_weight=pos_weight.to(logits.device))
    return (loss * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ms, ps, eids = [], [], [], []
    for feat, lead_x, global_x, y, m, eid in tqdm(loader, desc="eval", leave=False):
        logits = model(feat.to(device), lead_x.to(device), global_x.to(device))
        ys.append(y.numpy()); ms.append(m.numpy())
        ps.append(torch.sigmoid(logits).cpu().numpy())
        eids.extend(eid.tolist() if hasattr(eid, "tolist") else list(eid))
    return np.concatenate(ys), np.concatenate(ms), np.concatenate(ps), eids


def metrics_for(names, y, m, pred, prefix):
    out = {}
    aurocs = []
    for i, name in enumerate(names):
        mask = m[:, i] > 0.5
        yy, pp = y[mask, i], pred[mask, i]
        out[f"{prefix}_{name}_n"]     = int(mask.sum())
        out[f"{prefix}_{name}_pos"]   = int(yy.sum())
        out[f"{prefix}_{name}_auroc"] = safe_auc(yy, pp, "roc")
        out[f"{prefix}_{name}_auprc"] = safe_auc(yy, pp, "pr")
        if np.isfinite(out[f"{prefix}_{name}_auroc"]):
            aurocs.append(out[f"{prefix}_{name}_auroc"])
    out[f"{prefix}_mean_auroc"] = float(np.mean(aurocs)) if aurocs else float("nan")
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    spec = TASKS[args.task]

    df, feat_cols, features_z, lead_cache, global_cache, cache_idx = load_data(args, spec)
    feat_dim = features_z.shape[1]

    split     = df[spec["split_col"]].to_numpy()
    split_idx = {n: np.where(split == n)[0] for n in ["train", "val", "test"]}
    datasets  = {n: DiagDataset(df, spec, features_z, lead_cache, global_cache, cache_idx, idx)
                 for n, idx in split_idx.items()}
    loaders   = {
        "train":      make_loader(datasets["train"], args.batch_size, True,  args.pos_frac, args.num_workers),
        "train_eval": make_loader(datasets["train"], args.batch_size, False, args.pos_frac, args.num_workers),
        "val":        make_loader(datasets["val"],   args.batch_size, False, args.pos_frac, args.num_workers),
        "test":       make_loader(datasets["test"],  args.batch_size, False, args.pos_frac, args.num_workers),
    }

    pos = datasets["train"].y * datasets["train"].m
    neg = (1 - datasets["train"].y) * datasets["train"].m
    pos_weight = torch.as_tensor(
        np.clip(neg.sum(0) / np.maximum(pos.sum(0), 1.0), 1.0, args.pos_weight_cap),
        dtype=torch.float32)

    model = build_model(args.mode, feat_dim, len(spec["names"]), args).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    tag     = args.out_tag or f"diag_{args.mode}_{args.task}"
    out_dir = ROOT / "ecg-signal-modeling" / "outputs" / "models" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_val, bad = -np.inf, 0

    print(f"[{tag}] device={device}  feat_dim={feat_dim}  n_out={len(spec['names'])}", flush=True)

    if args.eval_only:
        if not best_path.exists():
            raise FileNotFoundError(f"--eval-only requires existing {best_path}")
        print(f"eval-only: loading {best_path}", flush=True)
    else:
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for feat, lead_x, global_x, y, m, _eid in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
                opt.zero_grad(set_to_none=True)
                logits = model(feat.to(device), lead_x.to(device), global_x.to(device))
                loss   = masked_bce(logits, y.to(device), m.to(device), pos_weight)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))

            vy, vm, vp, _ = predict(model, loaders["val"], device)
            vm_dict = metrics_for(spec["names"], vy, vm, vp, "val")
            score   = vm_dict["val_mean_auroc"]
            print(f"  epoch {epoch:2d}  train_loss={np.mean(losses):.4f}  val_auroc={score:.4f}", flush=True)

            if not best_path.exists() or (np.isfinite(score) and score > best_val):
                best_val = float(score) if np.isfinite(score) else best_val
                bad = 0
                torch.save({"model": model.state_dict(), "val_metrics": vm_dict}, best_path)
            else:
                bad += 1
            if bad >= args.patience:
                print(f"  early stop (patience={args.patience})", flush=True)
                break

    state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    if args.eval_only:
        vm_dict = state.get("val_metrics", {})
        best_val = float(np.mean([v for k, v in vm_dict.items()
                                   if k.endswith("_auroc") and np.isfinite(v)]) or float("nan"))

    all_metrics: dict = {"task": args.task, "mode": args.mode, "best_val_auroc": best_val}
    metric_dir = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
    pred_dir   = ROOT / "ecg-signal-modeling" / "outputs" / "predictions"
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    pred_frames = []
    for split_name in ["train_eval", "val", "test"]:
        prefix = "train" if split_name == "train_eval" else split_name
        y, m, pred, eids = predict(model, loaders[split_name], device)
        all_metrics.update(metrics_for(spec["names"], y, m, pred, prefix))
        frame = pd.DataFrame({"eid": eids, "split": prefix})
        for i, name in enumerate(spec["names"]):
            frame[f"y_{name}"]    = y[:, i]
            frame[f"mask_{name}"] = m[:, i]
            frame[f"pred_{name}"] = pred[:, i]
        pred_frames.append(frame)
    pd.concat(pred_frames, ignore_index=True).to_csv(
        pred_dir / f"{tag}_predictions.csv", index=False)

    metric_file = metric_dir / f"{tag}_metrics.json"
    with metric_file.open("w") as f:
        json.dump(all_metrics, f, indent=2)
    print(json.dumps(all_metrics, indent=2), flush=True)
    print(f"Saved metrics: {metric_file}", flush=True)


if __name__ == "__main__":
    main()
