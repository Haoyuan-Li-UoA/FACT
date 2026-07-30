# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-Clinical" paragraph.
#   - MissingAwareFeatureEncoder  = E_clin, the frozen clinical encoder that
#     produces h_i^clin (per-feature tokens + a learnable CLS token, with a
#     dedicated missing-aware token for absent features).
#   - ClinicalSetMAE              = the Set-MAE self-supervised pretraining
#     objective ("transfer the masked-reconstruction paradigm of MAE to
#     set-structured clinical feature encoding").
#   - ClinicalClassifier          = the downstream task head g_clin^s that
#     turns h_i^clin (optionally with Delta_i, injected upstream by the
#     training script) into p_clin,i^s = f_clin^s(c_i, Delta_i).
# Produces      : the Clinical-only branch's representation for every task;
#                 feeds the "FACT-Clinical" row of Table 1 and the Clinical
#                 columns of Table 3 (AF appendix).
# Checklist ref : 4.13 (architecture-level hyperparameters: d_model=128,
#                 n_heads=4, n_layers=3, dropout=0.10, mask_ratio=0.35).
# =============================================================================
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


@dataclass
class ClinicalPreprocessor:
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    means: dict[str, float]
    stds: dict[str, float]
    categorical_maps: dict[str, dict[str, int]]

    @classmethod
    def fit(cls, df: pd.DataFrame, feature_columns: Iterable[str]) -> "ClinicalPreprocessor":
        features = list(feature_columns)
        numeric_cols: list[str] = []
        categorical_cols: list[str] = []
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        cat_maps: dict[str, dict[str, int]] = {}

        for col in features:
            numeric = pd.to_numeric(df[col], errors="coerce")
            non_missing = df[col].notna().sum()
            numeric_non_missing = numeric.notna().sum()
            if non_missing > 0 and numeric_non_missing / non_missing >= 0.90:
                numeric_cols.append(col)
                mu = float(numeric.mean()) if numeric.notna().any() else 0.0
                sigma = float(numeric.std()) if numeric.notna().sum() > 1 else 1.0
                if not np.isfinite(sigma) or sigma < 1e-6:
                    sigma = 1.0
                means[col] = mu if np.isfinite(mu) else 0.0
                stds[col] = sigma
            else:
                categorical_cols.append(col)
                values = df[col].dropna().astype(str)
                vocab = {v: i + 1 for i, v in enumerate(sorted(values.unique()))}
                cat_maps[col] = vocab
                means[col] = 0.0
                stds[col] = 1.0

        return cls(
            feature_columns=features,
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            means=means,
            stds=stds,
            categorical_maps=cat_maps,
        )

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros((len(df), len(self.feature_columns)), dtype=np.float32)
        observed = np.zeros_like(values, dtype=np.float32)

        for j, col in enumerate(self.feature_columns):
            raw = df[col] if col in df.columns else pd.Series([np.nan] * len(df))
            mask = raw.notna().to_numpy(dtype=np.float32)
            observed[:, j] = mask

            if col in self.categorical_maps:
                vocab = self.categorical_maps[col]
                encoded = raw.astype(str).map(vocab).fillna(0).to_numpy(dtype=np.float32)
                scale = max(len(vocab), 1)
                values[:, j] = encoded / scale
            else:
                numeric = pd.to_numeric(raw, errors="coerce").astype(float)
                values[:, j] = ((numeric - self.means[col]) / self.stds[col]).fillna(0.0).to_numpy(dtype=np.float32)

        return values, observed

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ClinicalPreprocessor":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


class ClinicalArrayDataset(Dataset):
    def __init__(self, values: np.ndarray, observed: np.ndarray, labels: np.ndarray | None = None) -> None:
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.observed = torch.as_tensor(observed, dtype=torch.float32)
        self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, idx: int):
        if self.labels is None:
            return self.values[idx], self.observed[idx]
        return self.values[idx], self.observed[idx], self.labels[idx]


class MissingAwareFeatureEncoder(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.value_weight = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.value_bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.feature_embedding = nn.Embedding(n_features, d_model)
        self.missing_embedding = nn.Embedding(2, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, values: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, n_features = values.shape
        feature_ids = torch.arange(n_features, device=values.device).unsqueeze(0).expand(batch, -1)
        missing_ids = observed.long().clamp(0, 1)
        tokens = values.unsqueeze(-1) * self.value_weight.unsqueeze(0) + self.value_bias.unsqueeze(0)
        tokens = tokens + self.feature_embedding(feature_ids) + self.missing_embedding(missing_ids)
        cls = self.cls.expand(batch, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        encoded = self.norm(self.encoder(tokens))
        return encoded[:, 0], encoded[:, 1:]


class ClinicalSetMAE(nn.Module):
    def __init__(self, encoder: MissingAwareFeatureEncoder, mask_ratio: float = 0.35) -> None:
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.reconstruction_head = nn.Linear(encoder.d_model, 1)

    def forward(self, values: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        random_mask = (torch.rand_like(values) < self.mask_ratio) & (observed > 0)
        corrupted_values = values.masked_fill(random_mask, 0.0)
        corrupted_observed = observed.masked_fill(random_mask, 0.0)
        _, feature_tokens = self.encoder(corrupted_values, corrupted_observed)
        recon = self.reconstruction_head(feature_tokens).squeeze(-1)
        return recon, random_mask.float()


class ClinicalClassifier(nn.Module):
    def __init__(self, encoder: MissingAwareFeatureEncoder, dropout: float = 0.20) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.LayerNorm(encoder.d_model),
            nn.Dropout(dropout),
            nn.Linear(encoder.d_model, encoder.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(encoder.d_model, 1),
        )

    def forward(self, values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        cls, _ = self.encoder(values, observed)
        return self.head(cls).squeeze(-1)


class ClinicalMultiTaskModel(nn.Module):
    def __init__(
        self,
        encoder: MissingAwareFeatureEncoder,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        hidden = encoder.d_model
        self.shared = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.prevalent_head = nn.Linear(hidden, n_diseases)
        self.incident_head = nn.Linear(hidden, n_diseases)
        self.onset_head = nn.Linear(hidden, n_diseases * n_onset_bins)
        self.n_diseases = n_diseases
        self.n_onset_bins = n_onset_bins

    def forward(self, values: torch.Tensor, observed: torch.Tensor) -> dict[str, torch.Tensor]:
        cls, _ = self.encoder(values, observed)
        h = self.shared(cls)
        onset = self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins)
        return {
            "prevalent_logits": self.prevalent_head(h),
            "incident_logits": self.incident_head(h),
            "onset_logits": onset,
        }
