#!/usr/bin/env python3
"""Train clinical Set-MAE prognosis heads for AF/IHD disease cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.clinical_setmae import ClinicalPreprocessor, MissingAwareFeatureEncoder  # noqa: E402


BASE_MODEL_DIR = ROOT / "modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute"
TASKS = {
    "af": {
        "manifest": ROOT / "ukb_all/af_prognosis_clinical_manifest.csv",
        "prefix": "AF_prog",
    },
    "ihd": {
        "manifest": ROOT / "ukb_all/ihd_prognosis_clinical_manifest.csv",
        "prefix": "IHD_prog",
    },
}
DEFAULT_ENDPOINTS = ["death", "adverse", "adverse_or_death"]


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_auc(y: np.ndarray, p: np.ndarray, kind: str) -> float:
    y = y.astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def append_history(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def assign_split(df: pd.DataFrame, label_cols: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    key = pd.Series([""] * len(out), index=out.index)
    for col in label_cols:
        key = key + pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int).astype(str)
    out["_strat_key"] = key
    split = pd.Series(index=out.index, dtype="object")
    for _, group in out.groupby("_strat_key", dropna=False):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
        elif n == 2:
            n_train, n_val = 1, 0
        elif n == 1:
            n_train, n_val = 1, 0
        split.loc[idx[:n_train]] = "train"
        split.loc[idx[n_train:n_train + n_val]] = "val"
        split.loc[idx[n_train + n_val:]] = "test"
    out["split"] = split
    return out.drop(columns=["_strat_key"])


class PrognosisDataset(Dataset):
    def __init__(self, values: np.ndarray, observed: np.ndarray, labels: np.ndarray, masks: np.ndarray) -> None:
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.observed = torch.as_tensor(observed, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.masks = torch.as_tensor(masks, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, idx: int):
        return self.values[idx], self.observed[idx], self.labels[idx], self.masks[idx]


class EmbeddingDataset(Dataset):
    def __init__(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        masks: np.ndarray,
        token_observed: np.ndarray | None = None,
    ) -> None:
        self.embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.masks = torch.as_tensor(masks, dtype=torch.float32)
        self.token_observed = None if token_observed is None else torch.as_tensor(token_observed, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    def __getitem__(self, idx: int):
        if self.token_observed is not None:
            return self.embeddings[idx], self.token_observed[idx], self.labels[idx], self.masks[idx]
        return self.embeddings[idx], self.labels[idx], self.masks[idx]


class PrognosisHead(nn.Module):
    def __init__(self, encoder: MissingAwareFeatureEncoder, n_tasks: int, dropout: float, freeze_encoder: bool) -> None:
        super().__init__()
        self.encoder = encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        hidden = encoder.d_model
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_tasks),
        )

    def forward(self, values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        cls, _ = self.encoder(values, observed)
        return self.head(cls)


class EmbeddingPrognosisHead(nn.Module):
    def __init__(self, d_model: int, n_tasks: int, dropout: float) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_tasks),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.head(embeddings)


class AttentionPoolPrognosisHead(nn.Module):
    def __init__(self, d_model: int, n_tasks: int, dropout: float) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_tasks),
        )

    def forward(self, tokens: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        scores = self.score(tokens).squeeze(-1)
        scores = scores.masked_fill(observed <= 0, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(pooled)


class TokenTransformerPrognosisHead(nn.Module):
    def __init__(self, d_model: int, n_tasks: int, dropout: float, n_heads: int, n_layers: int) -> None:
        super().__init__()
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
        self.score = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_tasks),
        )

    def forward(self, tokens: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        padding_mask = observed <= 0
        refined = self.refiner(tokens, src_key_padding_mask=padding_mask)
        scores = self.score(refined).squeeze(-1).masked_fill(padding_mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = (refined * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(pooled)


def load_encoder(preprocessor: ClinicalPreprocessor, ckpt_path: Path, device: torch.device) -> MissingAwareFeatureEncoder:
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder = MissingAwareFeatureEncoder(
        n_features=len(preprocessor.feature_columns),
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.10,
    ).to(device)
    encoder.load_state_dict(ckpt["encoder"], strict=True)
    return encoder


def make_loader(
    preprocessor: ClinicalPreprocessor,
    df: pd.DataFrame,
    label_cols: list[str],
    mask_cols: list[str],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    values, observed = preprocessor.transform(df)
    labels = df[label_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    masks = df[mask_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    return DataLoader(
        PrognosisDataset(values, observed, labels, masks),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def encode_embeddings(
    encoder: MissingAwareFeatureEncoder,
    preprocessor: ClinicalPreprocessor,
    df: pd.DataFrame,
    batch_size: int,
    device: torch.device,
    representation: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    values, observed = preprocessor.transform(df)
    loader = DataLoader(
        ClinicalArrayForEncoding(values, observed),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    encoder.eval()
    chunks = []
    obs_chunks = []
    for batch_values, batch_observed in tqdm(loader, desc="encode clinical", leave=False):
        obs = batch_observed.to(device)
        cls, tokens = encoder(batch_values.to(device), obs)
        if representation == "cls":
            emb = cls
        elif representation == "token_mean":
            weights = obs.unsqueeze(-1)
            emb = (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        elif representation == "token_max":
            emb = tokens.masked_fill(obs.unsqueeze(-1) <= 0, -1e9).max(dim=1).values
            emb = torch.where(torch.isfinite(emb), emb, torch.zeros_like(emb))
        elif representation in {"attn_pool", "token_transformer"}:
            emb = tokens
            obs_chunks.append(batch_observed.numpy().astype(np.float32))
        else:
            raise ValueError(f"Unknown representation: {representation}")
        chunks.append(emb.cpu().numpy())
    token_observed = np.concatenate(obs_chunks, axis=0) if obs_chunks else None
    return np.concatenate(chunks, axis=0), token_observed


class ClinicalArrayForEncoding(Dataset):
    def __init__(self, values: np.ndarray, observed: np.ndarray) -> None:
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.observed = torch.as_tensor(observed, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, idx: int):
        return self.values[idx], self.observed[idx]


def make_embedding_loader(
    embeddings: np.ndarray,
    df: pd.DataFrame,
    label_cols: list[str],
    mask_cols: list[str],
    batch_size: int,
    shuffle: bool,
    token_observed: np.ndarray | None = None,
) -> DataLoader:
    labels = df[label_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    masks = df[mask_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    return DataLoader(
        EmbeddingDataset(embeddings, labels, masks, token_observed=token_observed),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def masked_bce(logits: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    raw = nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="none")
    return (raw * masks).sum() / masks.sum().clamp_min(1.0)


def train_epoch(model, loader, optimizer, device, pos_weight, desc: str) -> float:
    model.train()
    losses = []
    for batch in tqdm(loader, desc=desc, leave=False):
        if len(batch) == 4:
            values, observed, labels, masks = batch
            inputs = (values.to(device), observed.to(device))
        else:
            embeddings, labels, masks = batch
            inputs = (embeddings.to(device),)
        labels = labels.to(device)
        masks = masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(*inputs)
        loss = masked_bce(logits, labels, masks, pos_weight)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, labels, masks = [], [], []
    for batch in tqdm(loader, desc="predict", leave=False):
        if len(batch) == 4:
            values, observed, y, m = batch
            logits = model(values.to(device), observed.to(device))
        else:
            embeddings, y, m = batch
            logits = model(embeddings.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
        masks.append(m.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(masks)


def evaluate(model, loader, device, endpoints: list[str]) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    probs, labels, masks = predict(model, loader, device)
    metrics = {}
    for j, endpoint in enumerate(endpoints):
        valid = masks[:, j] > 0
        y = labels[valid, j]
        p = probs[valid, j]
        metrics[f"{endpoint}_auroc"] = safe_auc(y, p, "roc")
        metrics[f"{endpoint}_auprc"] = safe_auc(y, p, "pr")
        metrics[f"{endpoint}_positive_rate"] = float(y.mean()) if len(y) else float("nan")
        metrics[f"{endpoint}_n"] = int(len(y))
    metrics["mean_auroc"] = float(np.nanmean([metrics[f"{e}_auroc"] for e in endpoints]))
    metrics["mean_auprc"] = float(np.nanmean([metrics[f"{e}_auprc"] for e in endpoints]))
    return metrics, (probs, labels, masks)


def pos_weights(df: pd.DataFrame, label_cols: list[str], mask_cols: list[str]) -> torch.Tensor:
    weights = []
    for label_col, mask_col in zip(label_cols, mask_cols):
        valid = pd.to_numeric(df[mask_col], errors="coerce").fillna(0).to_numpy() > 0
        y = pd.to_numeric(df.loc[valid, label_col], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        pos = float(y.sum())
        neg = float(len(y) - pos)
        weights.append(neg / max(pos, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def run_task(task: str, args, preprocessor: ClinicalPreprocessor, device: torch.device) -> dict:
    cfg = TASKS[task]
    prefix = cfg["prefix"]
    endpoint_names = list(args.endpoints)
    endpoints = [f"{prefix}_{endpoint}_5y" for endpoint in endpoint_names]
    masks = [f"{col}_eligible" for col in endpoints]
    df = pd.read_csv(cfg["manifest"], low_memory=False)
    missing = [c for c in [*endpoints, *masks] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing requested prognosis columns in {cfg['manifest']}: {missing}")
    df = assign_split(df, endpoints, seed=args.seed)
    split_frames = {s: df[df["split"] == s].copy() for s in ["train", "val", "test"]}

    endpoint_tag = "_".join(endpoint_names)
    run_name = args.out_tag or f"clinical_prognosis_{task}_5y_{endpoint_tag}_{args.representation}"
    out_dir = ROOT / "modeling/outputs/models" / run_name
    metric_dir = ROOT / "modeling/outputs/metrics"
    pred_dir = ROOT / "modeling/outputs/predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    encoder = load_encoder(preprocessor, Path(args.clinical_ckpt), device)
    if args.freeze_encoder:
        encoded = {
            split: encode_embeddings(encoder, preprocessor, frame, args.batch_size, device, args.representation)
            for split, frame in split_frames.items()
        }
        embeddings = {split: item[0] for split, item in encoded.items()}
        token_observed = {split: item[1] for split, item in encoded.items()}
        if args.representation == "attn_pool":
            model = AttentionPoolPrognosisHead(encoder.d_model, n_tasks=len(endpoints), dropout=args.dropout).to(device)
        elif args.representation == "token_transformer":
            model = TokenTransformerPrognosisHead(
                encoder.d_model,
                n_tasks=len(endpoints),
                dropout=args.dropout,
                n_heads=args.token_heads,
                n_layers=args.token_layers,
            ).to(device)
        else:
            model = EmbeddingPrognosisHead(encoder.d_model, n_tasks=len(endpoints), dropout=args.dropout).to(device)
        loaders = {
            split: make_embedding_loader(
                embeddings[split],
                frame,
                endpoints,
                masks,
                args.batch_size,
                shuffle=(split == "train"),
                token_observed=token_observed[split],
            )
            for split, frame in split_frames.items()
        }
    else:
        model = PrognosisHead(encoder, n_tasks=len(endpoints), dropout=args.dropout, freeze_encoder=False).to(device)
        loaders = {
            split: make_loader(preprocessor, frame, endpoints, masks, args.batch_size, shuffle=(split == "train"))
            for split, frame in split_frames.items()
        }
    weight = pos_weights(split_frames["train"], endpoints, masks).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_score = -float("inf")
    bad = 0
    history_path = out_dir / "history.csv"
    best_path = out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, loaders["train"], optimizer, device, weight, f"{task} train {epoch}")
        val_metrics, _ = evaluate(model, loaders["val"], device, endpoint_names)
        row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        append_history(history_path, row)
        score = val_metrics["mean_auroc"]
        if score > best_score + args.min_delta:
            best_score = score
            bad = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_score": best_score, "args": vars(args)}, best_path)
        else:
            bad += 1
        print(f"[{task}] epoch={epoch} train={train_loss:.5f} val_mean_auroc={score:.5f} best={best_score:.5f} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break

    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    all_metrics = {}
    pred_frames = []
    for split, frame in split_frames.items():
        metrics, (probs, labels, mask_values) = evaluate(model, loaders[split], device, endpoint_names)
        all_metrics[split] = metrics
        pred = pd.DataFrame({"eid": frame["eid"].to_numpy(), "split": split})
        for j, endpoint in enumerate(endpoint_names):
            short = endpoint_names[j]
            pred[f"{short}_score"] = probs[:, j]
            pred[f"{short}_label"] = labels[:, j].astype(int)
            pred[f"{short}_eligible"] = mask_values[:, j].astype(int)
        pred_frames.append(pred)

    metrics_path = metric_dir / f"{run_name}_metrics.json"
    pred_path = pred_dir / f"{run_name}_predictions.csv"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_path, index=False)
    df[["eid", "split"]].to_csv(out_dir / "eid_split.csv", index=False)
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "task": task,
                "manifest": str(cfg["manifest"]),
                "endpoint_names": endpoint_names,
                "label_columns": endpoints,
                "eligible_columns": masks,
                "feature_columns": preprocessor.feature_columns,
                "freeze_encoder": args.freeze_encoder,
                "embedding_cached": args.freeze_encoder,
                "representation": args.representation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[{task}] test metrics: {json.dumps(all_metrics['test'], indent=2)}")
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train clinical Set-MAE 5-year prognosis heads.")
    parser.add_argument("--tasks", nargs="+", default=["af", "ihd"], choices=sorted(TASKS))
    parser.add_argument(
        "--endpoints",
        nargs="+",
        default=DEFAULT_ENDPOINTS,
        help="Endpoint suffixes under the task prefix, e.g. death adverse adverse_or_death or hf stroke for AF prognosis.",
    )
    parser.add_argument("--out-tag", default=None, help="Optional output tag for one-task runs.")
    parser.add_argument("--clinical-ckpt", default=str(BASE_MODEL_DIR / "multitask_best.pt"))
    parser.add_argument("--clinical-preprocessor", default=str(BASE_MODEL_DIR / "preprocessor.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--representation", choices=["cls", "token_mean", "token_max", "attn_pool", "token_transformer"], default="cls")
    parser.add_argument("--token-heads", type=int, default=4)
    parser.add_argument("--token-layers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    preprocessor = ClinicalPreprocessor.load(args.clinical_preprocessor)
    print(f"[clinical-prognosis] device={device} freeze_encoder={args.freeze_encoder} features={len(preprocessor.feature_columns)}")
    results = {task: run_task(task, args, preprocessor, device) for task in args.tasks}
    print(json.dumps({task: metrics["test"] for task, metrics in results.items()}, indent=2))


if __name__ == "__main__":
    main()
