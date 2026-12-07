#!/usr/bin/env python3
"""Train a small embedding-level ECG + clinical fusion head for prognosis.

This is intentionally not a score ensemble and not a CLS-only shortcut:

* ECG input is the penultimate patch-CNN embedding from the UKB-fine-tuned
  CODE/PULSE patch head.
* Clinical input is frozen Set-MAE feature-token embeddings, pooled by a
  trainable attention/transformer pooling module.
* Only the fusion head is trained; the ECG and clinical base checkpoints are
  read-only.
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

from modeling.ecdd.clinical_setmae import ClinicalPreprocessor  # noqa: E402
from modeling.scripts.finetune_code15_patch_on_ukb_prognosis import build_head, load_task_frame  # noqa: E402
from modeling.scripts.train_clinical_prognosis import ClinicalArrayForEncoding, load_encoder  # noqa: E402

BASE_CLINICAL = ROOT / "modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute"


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
    return float(roc_auc_score(y, score) if kind == "roc" else average_precision_score(y, score))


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
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


@torch.no_grad()
def encode_ecg_embeddings(df: pd.DataFrame, args, device: torch.device) -> np.ndarray:
    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patch_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")
    head = build_head(args).to(device)
    ckpt = torch.load(args.ecg_checkpoint_dir / "best.pt", map_location=device)
    head.load_state_dict(ckpt["patch_head"])
    head.eval()
    embs = []
    row_idx = df["row_idx"].astype(int).to_numpy()
    for start in tqdm(range(0, len(row_idx), args.encode_batch_size), desc="encode ecg", leave=False):
        idx = row_idx[start:start + args.encode_batch_size]
        cls = torch.as_tensor(np.array(cls_arr[idx], copy=True), dtype=torch.float32, device=device)
        patches = torch.as_tensor(np.array(patch_arr[idx], copy=True), dtype=torch.float32, device=device)
        emb = head.encoder_head.encode(cls, patches)
        embs.append(emb.float().cpu().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)


@torch.no_grad()
def encode_clinical_tokens(unique_eids: pd.Series, args, device: torch.device) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    preprocessor = ClinicalPreprocessor.load(args.clinical_preprocessor)
    usecols = ["eid", *preprocessor.feature_columns]
    raw = pd.read_csv(args.clinical_features, usecols=usecols, low_memory=False)
    raw["eid"] = pd.to_numeric(raw["eid"], errors="coerce").astype("Int64")
    ref = pd.DataFrame({"eid": pd.to_numeric(unique_eids, errors="coerce").astype("Int64")})
    frame = ref.merge(raw, on="eid", how="inner")
    if frame["eid"].nunique() != ref["eid"].nunique():
        missing = sorted(set(ref["eid"].dropna().astype(int)) - set(frame["eid"].dropna().astype(int)))
        raise RuntimeError(f"Missing clinical features for {len(missing)} eids; examples={missing[:5]}")

    encoder = load_encoder(preprocessor, args.clinical_ckpt, device)
    encoder.eval()
    values, observed = preprocessor.transform(frame)
    loader = DataLoader(
        ClinicalArrayForEncoding(values, observed),
        batch_size=args.encode_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    token_chunks = []
    obs_chunks = []
    for batch_values, batch_observed in tqdm(loader, desc="encode clinical tokens", leave=False):
        _, tokens = encoder(batch_values.to(device), batch_observed.to(device))
        token_chunks.append(tokens.float().cpu().numpy())
        obs_chunks.append(batch_observed.numpy().astype(np.float32))
    tokens = np.concatenate(token_chunks, axis=0).astype(np.float32)
    observed = np.concatenate(obs_chunks, axis=0).astype(np.float32)
    eid_to_idx = {int(eid): i for i, eid in enumerate(frame["eid"].astype(int).to_numpy())}
    return tokens, observed, eid_to_idx


class FusionDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        ecg_emb: np.ndarray,
        clinical_tokens: np.ndarray,
        clinical_observed: np.ndarray,
        eid_to_clinical_idx: dict[int, int],
        label_col: str,
    ) -> None:
        self.df = frame.reset_index(drop=True)
        self.ecg_emb = torch.as_tensor(ecg_emb, dtype=torch.float32)
        self.clinical_tokens = torch.as_tensor(clinical_tokens, dtype=torch.float32)
        self.clinical_observed = torch.as_tensor(clinical_observed, dtype=torch.float32)
        self.clin_idx = np.array([eid_to_clinical_idx[int(eid)] for eid in self.df["eid"]], dtype=np.int64)
        self.labels = pd.to_numeric(self.df[label_col], errors="coerce").fillna(0).astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        ci = int(self.clin_idx[idx])
        return (
            self.ecg_emb[idx],
            self.clinical_tokens[ci],
            self.clinical_observed[ci],
            torch.tensor(self.labels[idx], dtype=torch.float32),
            int(self.df.iloc[idx]["eid"]),
        )


class ClinicalTokenPool(nn.Module):
    def __init__(self, d_model: int, dropout: float, mode: str, n_heads: int, n_layers: int) -> None:
        super().__init__()
        self.mode = mode
        if mode == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.refiner = nn.TransformerEncoder(layer, num_layers=n_layers)
        else:
            self.refiner = None
        self.score = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, tokens: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        padding = observed <= 0
        h = self.refiner(tokens, src_key_padding_mask=padding) if self.refiner is not None else tokens
        scores = self.score(h).squeeze(-1).masked_fill(padding, -1e9)
        weights = torch.softmax(scores, dim=1)
        return (h * weights.unsqueeze(-1)).sum(dim=1)


class GatedEmbeddingFusion(nn.Module):
    def __init__(
        self,
        ecg_dim: int,
        clinical_dim: int,
        hidden_dim: int,
        dropout: float,
        clinical_pool: str,
        clinical_heads: int,
        clinical_layers: int,
    ) -> None:
        super().__init__()
        self.clinical_pooler = ClinicalTokenPool(clinical_dim, dropout, clinical_pool, clinical_heads, clinical_layers)
        self.ecg_proj = nn.Sequential(nn.LayerNorm(ecg_dim), nn.Linear(ecg_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.clin_proj = nn.Sequential(nn.LayerNorm(clinical_dim), nn.Linear(clinical_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        pair_dim = hidden_dim * 4
        self.gate = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim * 5 + 1),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 5 + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, ecg_emb: torch.Tensor, clinical_tokens: torch.Tensor, clinical_observed: torch.Tensor) -> torch.Tensor:
        e = self.ecg_proj(ecg_emb)
        c = self.clin_proj(self.clinical_pooler(clinical_tokens, clinical_observed))
        pair = torch.cat([c, e, torch.abs(c - e), c * e], dim=-1)
        gate = torch.sigmoid(self.gate(pair))
        fused = c + gate * e
        features = torch.cat([c, e, torch.abs(c - e), c * e, fused, gate], dim=-1)
        return self.out(features).squeeze(-1)


class CrossAttentionEmbeddingFusion(nn.Module):
    def __init__(
        self,
        ecg_dim: int,
        clinical_dim: int,
        hidden_dim: int,
        dropout: float,
        n_heads: int,
        n_layers: int,
    ) -> None:
        super().__init__()
        self.ecg_proj = nn.Sequential(nn.LayerNorm(ecg_dim), nn.Linear(ecg_dim, hidden_dim))
        self.clinical_proj = nn.Sequential(nn.LayerNorm(clinical_dim), nn.Linear(clinical_dim, hidden_dim))
        self.ecg_to_clinical = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attn": nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True),
                        "norm1": nn.LayerNorm(hidden_dim),
                        "ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 2, hidden_dim),
                            nn.Dropout(dropout),
                        ),
                        "norm2": nn.LayerNorm(hidden_dim),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.clinical_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, ecg_emb: torch.Tensor, clinical_tokens: torch.Tensor, clinical_observed: torch.Tensor) -> torch.Tensor:
        ecg = self.ecg_proj(ecg_emb).unsqueeze(1)
        clinical = self.clinical_proj(clinical_tokens)
        padding = clinical_observed <= 0
        for block in self.ecg_to_clinical:
            ctx, _ = block["attn"](ecg, clinical, clinical, key_padding_mask=padding, need_weights=False)
            ecg = block["norm1"](ecg + ctx)
            ecg = block["norm2"](ecg + block["ffn"](ecg))
        ecg = ecg.squeeze(1)
        clinical_scores = self.clinical_score(clinical).squeeze(-1).masked_fill(padding, -1e9)
        clinical_weights = torch.softmax(clinical_scores, dim=1)
        clinical_summary = (clinical * clinical_weights.unsqueeze(-1)).sum(dim=1)
        features = torch.cat([ecg, clinical_summary, torch.abs(ecg - clinical_summary), ecg * clinical_summary], dim=-1)
        return self.head(features).squeeze(-1)


def make_sampler(frame: pd.DataFrame, label_col: str, target_pos_frac: float) -> WeightedRandomSampler | None:
    y = pd.to_numeric(frame[label_col], errors="coerce").fillna(0).astype(int).to_numpy()
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(y == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def make_loader(ds: FusionDataset, batch_size: int, device: torch.device, sampler=None, shuffle=False) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=0,
        pin_memory=device.type == "cuda",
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


def train_epoch(model, loader, optimizer, device, pos_weight) -> float:
    model.train()
    losses = []
    for ecg_emb, clinical_tokens, clinical_observed, y, _ in tqdm(loader, desc="train", leave=False):
        optimizer.zero_grad(set_to_none=True)
        logits = model(ecg_emb.to(device), clinical_tokens.to(device), clinical_observed.to(device))
        y = y.to(device)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, loader, device) -> pd.DataFrame:
    model.eval()
    rows = []
    for ecg_emb, clinical_tokens, clinical_observed, y, eids in tqdm(loader, desc="predict", leave=False):
        score = torch.sigmoid(model(ecg_emb.to(device), clinical_tokens.to(device), clinical_observed.to(device))).cpu().numpy()
        for eid, yy, ss in zip(eids.tolist(), y.numpy(), score):
            rows.append({"eid": int(eid), "label": int(yy), "score": float(ss)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train embedding-level prognosis fusion on UKB ECG prognosis split.")
    parser.add_argument("--task", choices=["AF", "IHD", "af", "ihd"], required=True)
    parser.add_argument("--ecg-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "modeling/outputs/features/pulse_patch_lowq")
    parser.add_argument("--labels", type=Path, default=ROOT / "ukb_all/ecg_af_ihd_prognosis_labels.csv")
    parser.add_argument("--clinical-features", type=Path, default=ROOT / "ukb_all/clinical_features_raw.csv")
    parser.add_argument("--clinical-ckpt", type=Path, default=BASE_CLINICAL / "multitask_best.pt")
    parser.add_argument("--clinical-preprocessor", type=Path, default=BASE_CLINICAL / "preprocessor.json")
    parser.add_argument("--out-tag", required=True)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--encode-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--fusion-arch", choices=["gated", "crossattn"], default="gated")
    parser.add_argument("--clinical-pool", choices=["attn", "transformer"], default="attn")
    parser.add_argument("--clinical-heads", type=int, default=4)
    parser.add_argument("--clinical-layers", type=int, default=1)
    parser.add_argument("--train-pos-frac", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-metric", choices=["auprc", "auroc"], default="auprc")
    # ECG patch head construction args, matching CODE/UKB fine-tune checkpoints.
    parser.add_argument("--head-type", choices=["attention", "cnn", "multiscale", "transformer", "lead"], default="cnn")
    parser.add_argument("--cnn-channels", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=2)
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--n-queries", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--no-cls", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    task = args.task.upper()
    label_col = f"{task}_ecg_prog_death_{args.horizon}y"
    device = get_device(args.device)

    df = load_task_frame(args.feature_dir, args.labels, task, args.horizon)
    df = df.reset_index(drop=True)
    print(f"[embedding-fusion:{task}] rows={len(df)} eids={df['eid'].nunique()} label={label_col} device={device}")
    ecg_emb = encode_ecg_embeddings(df, args, device)
    clinical_tokens, clinical_observed, eid_to_clinical_idx = encode_clinical_tokens(df["eid"].drop_duplicates(), args, device)
    print(
        f"[embedding-fusion:{task}] ecg_emb={ecg_emb.shape} clinical_tokens={clinical_tokens.shape} "
        f"clinical_pool={args.clinical_pool}"
    )

    frames = {split: df[df["split"] == split].copy().reset_index(drop=True) for split in ["train", "val", "test"]}
    emb_by_split = {split: ecg_emb[frames[split].index.to_numpy()] for split in frames}
    # frames were reset, so slice by original boolean mask instead.
    emb_by_split = {}
    for split in ["train", "val", "test"]:
        mask = (df["split"] == split).to_numpy()
        emb_by_split[split] = ecg_emb[mask]
        eid_frame = frames[split].drop_duplicates("eid")
        print(
            f"[embedding-fusion:{task}] {split}: rows={len(frames[split])} eids={eid_frame['eid'].nunique()} "
            f"positives={int(eid_frame[label_col].sum())}"
        )

    datasets = {
        split: FusionDataset(frames[split], emb_by_split[split], clinical_tokens, clinical_observed, eid_to_clinical_idx, label_col)
        for split in ["train", "val", "test"]
    }
    sampler = make_sampler(frames["train"], label_col, args.train_pos_frac)
    pos_weight = torch.tensor(1.0, device=device) if sampler is not None else torch.tensor(
        (frames["train"][label_col].astype(int).eq(0).sum() / max(frames["train"][label_col].astype(int).sum(), 1)),
        device=device,
        dtype=torch.float32,
    )
    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, device, sampler=sampler),
        "val": make_loader(datasets["val"], args.batch_size, device),
        "test": make_loader(datasets["test"], args.batch_size, device),
    }

    if args.fusion_arch == "crossattn":
        model = CrossAttentionEmbeddingFusion(
            ecg_dim=ecg_emb.shape[1],
            clinical_dim=clinical_tokens.shape[2],
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            n_heads=args.clinical_heads,
            n_layers=args.clinical_layers,
        ).to(device)
    else:
        model = GatedEmbeddingFusion(
            ecg_dim=ecg_emb.shape[1],
            clinical_dim=clinical_tokens.shape[2],
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            clinical_pool=args.clinical_pool,
            clinical_heads=args.clinical_heads,
            clinical_layers=args.clinical_layers,
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_dir = ROOT / "modeling/outputs/models" / args.out_tag
    metric_dir = ROOT / "modeling/outputs/metrics"
    pred_dir = ROOT / "modeling/outputs/predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config.json", jsonable_args(args))

    best = -float("inf")
    bad = 0
    best_path = out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, device, pos_weight)
        val_pred = predict(model, loaders["val"], device)
        val_metrics, _ = aggregate_and_score(val_pred)
        score = val_metrics[args.selection_metric]
        append_csv(out_dir / "history.csv", {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        if np.isfinite(score) and score > best + args.min_delta:
            best = score
            bad = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_score": best, "args": jsonable_args(args)}, best_path)
        else:
            bad += 1
        print(
            f"[embedding-fusion:{task}] epoch={epoch} loss={loss:.4f} "
            f"val_auroc={val_metrics['auroc']:.4f} val_auprc={val_metrics['auprc']:.4f} "
            f"best_{args.selection_metric}={best:.4f} bad={bad}/{args.patience}",
            flush=True,
        )
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"[embedding-fusion:{task}] loaded best epoch={ckpt.get('epoch')}")

    metrics = {}
    pred_frames = []
    for split in ["train", "val", "test"]:
        pred_img = predict(model, loaders[split], device)
        split_metrics, pred_eid = aggregate_and_score(pred_img)
        pred_eid["split"] = split
        pred_eid["task"] = task
        metrics[split] = split_metrics
        pred_frames.append(pred_eid)

    save_json(metric_dir / f"{args.out_tag}_metrics.json", metrics)
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_dir / f"{args.out_tag}_predictions.csv", index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"[embedding-fusion:{task}] wrote {metric_dir / f'{args.out_tag}_metrics.json'}")


if __name__ == "__main__":
    main()
