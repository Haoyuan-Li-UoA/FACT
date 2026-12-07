#!/usr/bin/env python3
"""Train ECGFounder signal-only heads on cached features/tokens."""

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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "primary4": {
        "split_col": "split",
        "labels": ["AF", "IHD", "AF_5y", "IHD_5y"],
        "masks": [None, None, "eligible_AF_5y", "eligible_IHD_5y"],
        "names": ["AF_prevalent", "IHD_prevalent", "AF_5y_incident", "IHD_5y_incident"],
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
    p.add_argument("--features", default="ecg-signal-modeling/outputs/features/ecgfounder_12lead_ukb_signal_tasks.npz")
    p.add_argument("--lead-features", default="", help="Optional cache with `lead_features` shaped [N, 12, D].")
    p.add_argument("--task", choices=sorted(TASKS), default="primary4")
    p.add_argument(
        "--arch",
        choices=[
            "global",
            "global_token_meanmax",
            "token_meanmax",
            "token_attn",
            "token_cnn",
            "token_transformer",
            "lead_meanmax",
            "lead_attn",
            "lead_transformer",
            "global_plus_lead_attn",
        ],
        default="global",
    )
    p.add_argument("--out-tag", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--feature-noise", type=float, default=0.0, help="Stddev of Gaussian noise added to global features during training.")
    p.add_argument("--token-dropout", type=float, default=0.0, help="Probability of dropping temporal tokens during training.")
    p.add_argument("--lead-dropout", type=float, default=0.0, help="Probability of dropping lead embeddings during training.")
    p.add_argument("--mixup-alpha", type=float, default=0.0, help="Beta(alpha, alpha) mixup on cached embeddings during training.")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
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
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


class SignalFeatureDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        features: np.ndarray,
        tokens: np.ndarray,
        spec: dict,
        lead_features: np.ndarray | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.features = features
        self.tokens = tokens
        self.lead_features = lead_features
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

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fidx = int(row["feature_index"])
        return (
            torch.as_tensor(self.features[fidx], dtype=torch.float32),
            torch.as_tensor(self.tokens[fidx], dtype=torch.float32),
            torch.as_tensor(self.lead_features[fidx], dtype=torch.float32)
            if self.lead_features is not None
            else torch.empty(0, dtype=torch.float32),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(self.m[idx], dtype=torch.float32),
            int(row["eid"]),
        )


class SignalHead(nn.Module):
    def __init__(
        self,
        arch: str,
        feature_dim: int,
        token_dim: int,
        n_out: int,
        hidden: int,
        dropout: float,
        lead_dim: int | None = None,
    ):
        super().__init__()
        self.arch = arch
        self.needs_leads = arch.startswith("lead_") or arch == "global_plus_lead_attn"
        if arch == "global":
            rep_dim = feature_dim
            self.pool = None
        elif arch == "global_token_meanmax":
            rep_dim = feature_dim + token_dim * 2
            self.pool = None
        elif arch == "token_meanmax":
            rep_dim = token_dim * 2
            self.pool = None
        elif arch == "token_attn":
            rep_dim = token_dim
            self.attn = nn.Sequential(nn.Linear(token_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        elif arch == "token_cnn":
            rep_dim = hidden * 2
            self.cnn = nn.Sequential(
                nn.Conv1d(token_dim, hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
                nn.GELU(),
            )
        elif arch == "token_transformer":
            rep_dim = token_dim
            layer = nn.TransformerEncoderLayer(d_model=token_dim, nhead=8, dim_feedforward=hidden * 4, dropout=dropout, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=2)
            self.cls = nn.Parameter(torch.zeros(1, 1, token_dim))
        elif arch == "lead_meanmax":
            if lead_dim is None:
                raise ValueError("lead_features are required for lead_meanmax")
            rep_dim = lead_dim * 2
            self.pool = None
        elif arch == "lead_attn":
            if lead_dim is None:
                raise ValueError("lead_features are required for lead_attn")
            rep_dim = lead_dim
            self.lead_attn = nn.Sequential(nn.Linear(lead_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        elif arch == "lead_transformer":
            if lead_dim is None:
                raise ValueError("lead_features are required for lead_transformer")
            rep_dim = lead_dim
            layer = nn.TransformerEncoderLayer(d_model=lead_dim, nhead=8, dim_feedforward=hidden * 4, dropout=dropout, batch_first=True)
            self.lead_pos = nn.Parameter(torch.zeros(1, 12, lead_dim))
            self.lead_cls = nn.Parameter(torch.zeros(1, 1, lead_dim))
            self.lead_transformer = nn.TransformerEncoder(layer, num_layers=2)
        elif arch == "global_plus_lead_attn":
            if lead_dim is None:
                raise ValueError("lead_features are required for global_plus_lead_attn")
            rep_dim = feature_dim + lead_dim
            self.lead_attn = nn.Sequential(nn.Linear(lead_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(
            nn.LayerNorm(rep_dim),
            nn.Linear(rep_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def forward(self, features, tokens, lead_features=None):
        if self.arch == "global":
            rep = features
        elif self.arch == "global_token_meanmax":
            rep = torch.cat([features, tokens.mean(1), tokens.max(1).values], dim=1)
        elif self.arch == "token_meanmax":
            rep = torch.cat([tokens.mean(1), tokens.max(1).values], dim=1)
        elif self.arch == "token_attn":
            w = torch.softmax(self.attn(tokens).squeeze(-1), dim=1)
            rep = torch.einsum("bt,btd->bd", w, tokens)
        elif self.arch == "token_cnn":
            x = self.cnn(tokens.transpose(1, 2))
            rep = torch.cat([x.mean(-1), x.max(-1).values], dim=1)
        elif self.arch == "token_transformer":
            cls = self.cls.expand(tokens.shape[0], -1, -1)
            x = self.transformer(torch.cat([cls, tokens], dim=1))
            rep = x[:, 0]
        elif self.arch == "lead_meanmax":
            rep = torch.cat([lead_features.mean(1), lead_features.max(1).values], dim=1)
        elif self.arch == "lead_attn":
            w = torch.softmax(self.lead_attn(lead_features).squeeze(-1), dim=1)
            rep = torch.einsum("bl,bld->bd", w, lead_features)
        elif self.arch == "lead_transformer":
            cls = self.lead_cls.expand(lead_features.shape[0], -1, -1)
            x = self.lead_transformer(torch.cat([cls, lead_features + self.lead_pos], dim=1))
            rep = x[:, 0]
        elif self.arch == "global_plus_lead_attn":
            w = torch.softmax(self.lead_attn(lead_features).squeeze(-1), dim=1)
            lead_rep = torch.einsum("bl,bld->bd", w, lead_features)
            rep = torch.cat([features, lead_rep], dim=1)
        return self.head(rep)


def make_loader(ds: SignalFeatureDataset, split_df: pd.DataFrame, batch_size: int, train: bool, pos_frac: float, num_workers: int):
    if not train:
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    y = ds.y
    m = ds.m
    any_pos = ((y == 1) & (m == 1)).any(axis=1)
    n_pos = int(any_pos.sum())
    n_neg = len(any_pos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    w_pos = float(pos_frac / (1.0 - pos_frac)) * float(n_neg / n_pos)
    weights = np.where(any_pos, w_pos, 1.0).astype(np.float32)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)


def masked_loss(logits, y, m, pos_weight):
    raw = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight.to(y.device))
    return (raw * m).sum() / m.sum().clamp_min(1.0)


def apply_train_augmentation(feat, tok, lead, y, m, args):
    if args.mixup_alpha > 0 and feat.shape[0] > 1:
        lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
        perm = torch.randperm(feat.shape[0], device=feat.device)
        feat = lam * feat + (1.0 - lam) * feat[perm]
        tok = lam * tok + (1.0 - lam) * tok[perm]
        if lead is not None:
            lead = lam * lead + (1.0 - lam) * lead[perm]
        y = lam * y + (1.0 - lam) * y[perm]
        m = m * m[perm]

    if args.feature_noise > 0:
        feat = feat + torch.randn_like(feat) * args.feature_noise
        tok = tok + torch.randn_like(tok) * args.feature_noise
        if lead is not None:
            lead = lead + torch.randn_like(lead) * args.feature_noise

    if args.token_dropout > 0:
        keep = (torch.rand(tok.shape[:2], device=tok.device) >= args.token_dropout).unsqueeze(-1)
        tok = tok * keep.to(tok.dtype)

    if lead is not None and args.lead_dropout > 0:
        keep = (torch.rand(lead.shape[:2], device=lead.device) >= args.lead_dropout).unsqueeze(-1)
        all_dropped = ~keep.squeeze(-1).any(dim=1)
        if all_dropped.any():
            rescue = torch.randint(0, lead.shape[1], (int(all_dropped.sum()),), device=lead.device)
            keep[all_dropped, rescue, 0] = True
        lead = lead * keep.to(lead.dtype)

    return feat, tok, lead, y, m


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    eids, ys, ms, ps = [], [], [], []
    for feat, tok, lead, y, m, batch_eids in tqdm(loader, desc="predict", leave=False):
        lead = lead.to(device) if lead.numel() else None
        logits = model(feat.to(device), tok.to(device), lead)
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

    manifest = pd.read_csv(ROOT / args.manifest)
    cache = np.load(ROOT / args.features)
    if "manifest_index" in cache:
        manifest_index = cache["manifest_index"].astype(int)
        df = manifest.iloc[manifest_index].copy()
        df["feature_index"] = np.arange(len(df))
    elif len(cache["features"]) == len(manifest):
        df = manifest.copy()
        df["feature_index"] = np.arange(len(df))
    else:
        eids = cache["eids"].astype(int)
        feature_index = pd.DataFrame({"eid": eids, "feature_index": np.arange(len(eids))})
        df = manifest.merge(feature_index, on="eid", how="inner")
    df = df[df[spec["split_col"]].isin(["train", "val", "test"])].copy()

    features = cache["features"]
    tokens = cache["tokens"]
    lead_features = None
    if args.lead_features:
        lead_cache = np.load(ROOT / args.lead_features)
        lead_features = lead_cache["lead_features"]
        if len(lead_features) != len(features):
            raise ValueError(
                f"Lead feature cache length ({len(lead_features)}) does not match feature cache length ({len(features)}). "
                "Use caches extracted from the same manifest/order."
            )
        if "manifest_index" in lead_cache and "manifest_index" in cache and not np.array_equal(
            lead_cache["manifest_index"], cache["manifest_index"]
        ):
            raise ValueError("Lead feature cache manifest indexes do not match the main feature cache order.")
        if "eids" in lead_cache and "eids" in cache and not np.array_equal(lead_cache["eids"], cache["eids"]):
            raise ValueError("Lead feature cache eids do not match the main feature cache eids/order.")
    lead_dim = int(lead_features.shape[2]) if lead_features is not None else None
    names = spec["names"]
    n_out = len(names)
    train_df = df[df[spec["split_col"]] == "train"].copy()
    val_df = df[df[spec["split_col"]] == "val"].copy()
    test_df = df[df[spec["split_col"]] == "test"].copy()

    train_ds = SignalFeatureDataset(train_df, features, tokens, spec, lead_features)
    val_ds = SignalFeatureDataset(val_df, features, tokens, spec, lead_features)
    test_ds = SignalFeatureDataset(test_df, features, tokens, spec, lead_features)
    train_loader = make_loader(train_ds, train_df, args.batch_size, True, args.pos_frac, args.num_workers)
    train_eval_loader = make_loader(train_ds, train_df, args.batch_size, False, args.pos_frac, args.num_workers)
    val_loader = make_loader(val_ds, val_df, args.batch_size, False, args.pos_frac, args.num_workers)
    test_loader = make_loader(test_ds, test_df, args.batch_size, False, args.pos_frac, args.num_workers)

    pos = train_ds.y * train_ds.m
    neg = (1 - train_ds.y) * train_ds.m
    pos_weight = torch.as_tensor(np.clip(neg.sum(0) / np.maximum(pos.sum(0), 1.0), 1.0, 100.0), dtype=torch.float32)
    model = SignalHead(args.arch, features.shape[1], tokens.shape[2], n_out, args.hidden, args.dropout, lead_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    tag = args.out_tag or f"ecgfounder_12lead_{args.task}_{args.arch}"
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
        for feat, tok, lead, y, m, _ in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            opt.zero_grad(set_to_none=True)
            feat = feat.to(device)
            tok = tok.to(device)
            lead = lead.to(device) if lead.numel() else None
            y = y.to(device)
            m = m.to(device)
            feat, tok, lead, y, m = apply_train_augmentation(feat, tok, lead, y, m, args)
            logits = model(feat, tok, lead)
            loss = masked_loss(logits, y, m, pos_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        _, vy, vm, vp = predict(model, val_loader, device)
        val_metrics = metrics_for(names, vy, vm, vp, "val")
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metrics}
        append_csv(out_dir / "history.csv", row)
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
    all_rows = []
    final_metrics = {"best_val_mean_auroc": float(best_val), "task": args.task, "arch": args.arch}
    for split_name, loader in [("train", train_eval_loader), ("val", val_loader), ("test", test_loader)]:
        e, y, m, p = predict(model, loader, device)
        final_metrics.update(metrics_for(names, y, m, p, split_name))
        for i, eid in enumerate(e):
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
