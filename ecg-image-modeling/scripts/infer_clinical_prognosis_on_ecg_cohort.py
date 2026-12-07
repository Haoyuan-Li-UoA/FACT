#!/usr/bin/env python3
"""Run trained clinical prognosis heads on the ECG prognosis cohort.

The reference ECG prediction file supplies the exact eid/split/label used for
ECG evaluation. Clinical scores are generated from the raw clinical feature
table and written in the same row-level schema for aligned score fusion.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.clinical_setmae import ClinicalPreprocessor  # noqa: E402
from modeling.scripts.train_clinical_prognosis import (  # noqa: E402
    AttentionPoolPrognosisHead,
    ClinicalArrayForEncoding,
    EmbeddingPrognosisHead,
    TokenTransformerPrognosisHead,
    load_encoder,
)


MODEL_DIRS = {
    ("AF", "cls"): ROOT / "modeling/outputs/models/clinical_prognosis_af_5y",
    ("AF", "attn_pool"): ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_attn_pool",
    ("AF", "token_mean"): ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_token_mean",
    ("AF", "token_transformer"): ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_token_transformer",
    ("IHD", "cls"): ROOT / "modeling/outputs/models/clinical_prognosis_ihd_5y",
    ("IHD", "attn_pool"): ROOT / "modeling/outputs/models/clinical_prognosis_ihd_5y_attn_pool",
    ("IHD", "token_mean"): ROOT / "modeling/outputs/models/clinical_prognosis_ihd_5y_token_mean",
    ("IHD", "token_transformer"): ROOT / "modeling/outputs/models/clinical_prognosis_ihd_5y_token_transformer",
}
BASE_MODEL_DIR = ROOT / "modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute"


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


def read_reference(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    out = df[["eid", "split", "label"]].drop_duplicates("eid").copy()
    out["eid"] = pd.to_numeric(out["eid"], errors="coerce").astype("Int64")
    out["label"] = pd.to_numeric(out["label"], errors="coerce").fillna(0).astype(int)
    return out.dropna(subset=["eid"]).copy()


def load_feature_rows(path: Path, preprocessor: ClinicalPreprocessor, ref: pd.DataFrame) -> pd.DataFrame:
    cols = ["eid", *preprocessor.feature_columns]
    raw = pd.read_csv(path, usecols=cols, low_memory=False)
    raw["eid"] = pd.to_numeric(raw["eid"], errors="coerce").astype("Int64")
    df = ref.merge(raw, on="eid", how="inner")
    missing = sorted(set(ref["eid"].dropna().astype(int)) - set(df["eid"].dropna().astype(int)))
    if missing:
        print(f"[clinical-ecg-infer] missing clinical features for {len(missing)} eids; examples={missing[:5]}")
    return df


def build_head(representation: str, d_model: int, dropout: float, token_heads: int, token_layers: int):
    if representation == "attn_pool":
        return AttentionPoolPrognosisHead(d_model, n_tasks=3, dropout=dropout)
    if representation == "token_transformer":
        return TokenTransformerPrognosisHead(d_model, n_tasks=3, dropout=dropout, n_heads=token_heads, n_layers=token_layers)
    return EmbeddingPrognosisHead(d_model, n_tasks=3, dropout=dropout)


@torch.no_grad()
def encode(
    encoder,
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
        pin_memory=device.type == "cuda",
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
            raise ValueError(representation)
        chunks.append(emb.cpu().numpy())
    token_observed = np.concatenate(obs_chunks, axis=0) if obs_chunks else None
    return np.concatenate(chunks, axis=0), token_observed


class InferenceDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, token_observed: np.ndarray | None = None) -> None:
        self.embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        self.token_observed = None if token_observed is None else torch.as_tensor(token_observed, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    def __getitem__(self, idx: int):
        if self.token_observed is None:
            return self.embeddings[idx]
        return self.embeddings[idx], self.token_observed[idx]


@torch.no_grad()
def predict_scores(model, embeddings: np.ndarray, token_observed: np.ndarray | None, batch_size: int, device: torch.device) -> np.ndarray:
    loader = DataLoader(
        InferenceDataset(embeddings, token_observed),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    chunks = []
    for batch in tqdm(loader, desc="predict clinical", leave=False):
        if isinstance(batch, list) or isinstance(batch, tuple):
            logits = model(batch[0].to(device), batch[1].to(device))
        else:
            logits = model(batch.to(device))
        chunks.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def metrics_by_split(pred: pd.DataFrame) -> dict:
    out = {}
    for split, part in pred.groupby("split"):
        y = part["death_label"].to_numpy(int)
        s = part["death_score"].to_numpy(float)
        out[split] = {
            "death_auroc": safe_metric(y, s, "roc"),
            "death_auprc": safe_metric(y, s, "pr"),
            "death_positive_rate": float(np.mean(y)) if len(y) else float("nan"),
            "death_n": int(len(y)),
            "death_positives": int(np.sum(y)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer clinical prognosis scores on ECG prognosis split/labels.")
    parser.add_argument("--task", choices=["AF", "IHD", "af", "ihd"], required=True)
    parser.add_argument("--representation", choices=["cls", "token_mean", "token_max", "attn_pool", "token_transformer"], required=True)
    parser.add_argument("--ecg-reference-pred", type=Path, required=True)
    parser.add_argument("--clinical-features", type=Path, default=ROOT / "ukb_all/clinical_features_raw.csv")
    parser.add_argument("--clinical-ckpt", type=Path, default=BASE_MODEL_DIR / "multitask_best.pt")
    parser.add_argument("--clinical-preprocessor", type=Path, default=BASE_MODEL_DIR / "preprocessor.json")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--out-tag", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    task = args.task.upper()
    device = get_device(args.device)
    model_dir = args.model_dir or MODEL_DIRS[(task, args.representation)]
    ckpt = torch.load(model_dir / "best.pt", map_location=device)
    ckpt_args = ckpt.get("args", {}) or {}
    dropout = float(ckpt_args.get("dropout", 0.20))
    token_heads = int(ckpt_args.get("token_heads", 4) or 4)
    token_layers = int(ckpt_args.get("token_layers", 1) or 1)

    preprocessor = ClinicalPreprocessor.load(args.clinical_preprocessor)
    ref = read_reference(args.ecg_reference_pred)
    df = load_feature_rows(args.clinical_features, preprocessor, ref)
    print(
        f"[clinical-ecg-infer] task={task} rep={args.representation} rows={len(df)} "
        f"ref_eids={ref['eid'].nunique()} covered={df['eid'].nunique()} model={model_dir}"
    )

    encoder = load_encoder(preprocessor, args.clinical_ckpt, device)
    embeddings, token_observed = encode(encoder, preprocessor, df, args.batch_size, device, args.representation)
    model = build_head(args.representation, encoder.d_model, dropout, token_heads, token_layers).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    probs = predict_scores(model, embeddings, token_observed, args.batch_size, device)

    pred = pd.DataFrame(
        {
            "eid": df["eid"].astype(int).to_numpy(),
            "split": df["split"].to_numpy(),
            "death_score": probs[:, 0],
            "death_label": df["label"].astype(int).to_numpy(),
            "death_eligible": 1,
        }
    )
    metrics = metrics_by_split(pred)

    out_tag = args.out_tag or f"clinical_prognosis_{task.lower()}_5y_{args.representation}_ecg_aligned"
    metric_dir = ROOT / "modeling/outputs/metrics"
    pred_dir = ROOT / "modeling/outputs/predictions"
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_path = metric_dir / f"{out_tag}_metrics.json"
    pred_path = pred_dir / f"{out_tag}_predictions.csv"
    metric_path.write_text(
        json.dumps(
            {
                "source": {
                    "task": task,
                    "representation": args.representation,
                    "model_dir": str(model_dir),
                    "ecg_reference_pred": str(args.ecg_reference_pred),
                    "clinical_features": str(args.clinical_features),
                    "n_reference_eids": int(ref["eid"].nunique()),
                    "n_covered_eids": int(df["eid"].nunique()),
                },
                **metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pred.to_csv(pred_path, index=False)
    print(json.dumps(metrics, indent=2))
    print(f"[clinical-ecg-infer] wrote {metric_path}")
    print(f"[clinical-ecg-infer] wrote {pred_path}")


if __name__ == "__main__":
    main()
