"""Cross-modal fusion: ECG patches (Q) × clinical tokens (K/V) → scaled dot-product attention.

Implements the Across-Attention Fusion from the thesis methodology (Chapter 3).
Both encoders are frozen; only W_q, W_k, W_v, and the multitask head are trained.

The practical downstream model keeps three clean signals:
1. ECG→clinical cross-attention interaction vector.
2. CLIP-pretrained ECG projection vector.
3. Clinical encoder CLS vector.

Keeping the clinical CLS path is important because the interaction branch alone can
discard strong global clinical risk information that the clinical-only model already
learned without using outcome leakage.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clinical_setmae import MissingAwareFeatureEncoder
from .pulse_encoder import ECGPulseEncoder, VISION_DIM

CLIN_DIM = 128  # MissingAwareFeatureEncoder default d_model


class CrossModalFusion(nn.Module):
    """Single cross-attention block following the thesis formula:

        F_v = softmax( (Î W_q)(Ĉ W_k)^T / √d ) · (Ĉ W_v)

    ECG patch tokens → Query
    Clinical per-feature tokens → Key, Value
    Output: mean-pooled fused representation (B, d_attn)
    """

    def __init__(
        self,
        ecg_dim: int = VISION_DIM,
        clin_dim: int = CLIN_DIM,
        d_attn: int = 256,
    ) -> None:
        super().__init__()
        self.W_q = nn.Linear(ecg_dim, d_attn, bias=False)
        self.W_k = nn.Linear(clin_dim, d_attn, bias=False)
        self.W_v = nn.Linear(clin_dim, d_attn, bias=False)
        self.scale = 1.0 / math.sqrt(d_attn)

    def forward(
        self,
        ecg_patches: torch.Tensor,   # (B, n_patches, ecg_dim)
        clin_tokens: torch.Tensor,   # (B, n_features, clin_dim)
    ) -> torch.Tensor:               # (B, d_attn)
        Q = self.W_q(ecg_patches)                                      # (B, n_patches, d_attn)
        K = self.W_k(clin_tokens)                                      # (B, n_features, d_attn)
        V = self.W_v(clin_tokens)                                      # (B, n_features, d_attn)
        attn = torch.softmax(Q @ K.transpose(-2, -1) * self.scale, dim=-1)  # (B, n_patches, n_features)
        F_v = attn @ V                                                 # (B, n_patches, d_attn)
        return F_v.mean(dim=1)                                         # (B, d_attn)


class FusionMultiTaskModel(nn.Module):
    """Full fusion model: frozen ECG ViT + frozen clinical encoder + trainable cross-attention + head.

    Trainable parameters: CrossModalFusion (W_q, W_k, W_v) + shared_mlp + task heads.
    Frozen parameters: ecg_encoder.vit, clin_encoder (all).
    """

    def __init__(
        self,
        ecg_encoder: ECGPulseEncoder,
        clin_encoder: MissingAwareFeatureEncoder,
        ecg_clip_proj: nn.Module | None = None,
        ecg_clip_dim: int = 0,
        d_attn: int = 256,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.10,
        use_clinical_cls: bool = True,
        clinical_logit_residual: bool = False,
        residual_scale: float = 0.10,
    ) -> None:
        super().__init__()
        self.ecg_encoder = ecg_encoder
        self.clin_encoder = clin_encoder
        self.ecg_clip_proj = ecg_clip_proj
        self.ecg_clip_dim = int(ecg_clip_dim) if ecg_clip_proj is not None else 0
        self.use_clinical_cls = bool(use_clinical_cls)
        self.clinical_logit_residual = bool(clinical_logit_residual)
        self.clinical_cls_dim = int(clin_encoder.d_model) if self.use_clinical_cls else 0
        if self.ecg_clip_proj is not None:
            for p in self.ecg_clip_proj.parameters():
                p.requires_grad_(False)
        self.fusion = CrossModalFusion(VISION_DIM, clin_encoder.d_model, d_attn)
        self.n_diseases = n_diseases
        self.n_onset_bins = n_onset_bins
        shared_in = d_attn + self.ecg_clip_dim + self.clinical_cls_dim

        self.shared_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(shared_in, d_attn),
            nn.GELU(),
            nn.LayerNorm(d_attn),
        )
        self.prevalent_head = nn.Linear(d_attn, n_diseases)
        self.incident_head = nn.Linear(d_attn, n_diseases)
        self.onset_head = nn.Linear(d_attn, n_diseases * n_onset_bins)
        if self.clinical_logit_residual:
            self.clinical_shared = nn.Sequential(
                nn.LayerNorm(clin_encoder.d_model),
                nn.Dropout(dropout),
                nn.Linear(clin_encoder.d_model, clin_encoder.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.clinical_prevalent_head = nn.Linear(clin_encoder.d_model, n_diseases)
            self.clinical_incident_head = nn.Linear(clin_encoder.d_model, n_diseases)
            self.clinical_onset_head = nn.Linear(clin_encoder.d_model, n_diseases * n_onset_bins)
            self.log_residual_scale = nn.Parameter(torch.tensor(float(residual_scale)).log())
            for module in [
                self.clinical_shared,
                self.clinical_prevalent_head,
                self.clinical_incident_head,
                self.clinical_onset_head,
            ]:
                for p in module.parameters():
                    p.requires_grad_(False)
                module.eval()
        else:
            self.clinical_shared = None
            self.clinical_prevalent_head = None
            self.clinical_incident_head = None
            self.clinical_onset_head = None
            self.log_residual_scale = None

    def load_clinical_heads(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load frozen clinical-only downstream heads for residual-logit fusion."""
        if not self.clinical_logit_residual:
            raise RuntimeError("clinical_logit_residual is disabled")
        assert self.clinical_shared is not None
        assert self.clinical_prevalent_head is not None
        assert self.clinical_incident_head is not None
        assert self.clinical_onset_head is not None

        def subset(prefix: str) -> dict[str, torch.Tensor]:
            head = prefix + "."
            return {k[len(head):]: v for k, v in state_dict.items() if k.startswith(head)}

        self.clinical_shared.load_state_dict(subset("shared"))
        self.clinical_prevalent_head.load_state_dict(subset("prevalent_head"))
        self.clinical_incident_head.load_state_dict(subset("incident_head"))
        self.clinical_onset_head.load_state_dict(subset("onset_head"))

    def forward(
        self,
        pixel_values: torch.Tensor,    # (B, 3, 336, 336)
        clin_values: torch.Tensor,     # (B, n_features)
        clin_observed: torch.Tensor,   # (B, n_features)
    ) -> dict[str, torch.Tensor]:
        ecg_cls, patches = self.ecg_encoder.encode_raw(pixel_values)   # (B, 1024), (B, 196, 1024)
        clin_cls, clin_tokens = self.clin_encoder(clin_values, clin_observed)
        z_parts = [self.fusion(patches, clin_tokens)]                  # (B, d_attn)
        if self.ecg_clip_proj is not None:
            z_clip = F.normalize(self.ecg_clip_proj(ecg_cls), dim=-1)  # (B, ecg_clip_dim)
            z_parts.append(z_clip)
        if self.use_clinical_cls:
            z_parts.append(F.normalize(clin_cls, dim=-1))              # (B, clinical_cls_dim)
        z = torch.cat(z_parts, dim=-1)
        h = self.shared_mlp(z)
        prev_logits = self.prevalent_head(h)
        inc_logits = self.incident_head(h)
        onset = self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins)
        if self.clinical_logit_residual:
            assert self.clinical_shared is not None
            assert self.clinical_prevalent_head is not None
            assert self.clinical_incident_head is not None
            assert self.clinical_onset_head is not None
            with torch.no_grad():
                h_clin = self.clinical_shared(clin_cls)
                base_prev = self.clinical_prevalent_head(h_clin)
                base_inc = self.clinical_incident_head(h_clin)
                base_onset = self.clinical_onset_head(h_clin).view(-1, self.n_diseases, self.n_onset_bins)
            scale = self.log_residual_scale.exp().clamp(0.0, 1.0)
            prev_logits = base_prev + scale * prev_logits
            inc_logits = base_inc + scale * inc_logits
            onset = base_onset + scale * onset
        return {
            "prevalent_logits": prev_logits,
            "incident_logits": inc_logits,
            "onset_logits": onset,
        }

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only the parameters that should be trained (fusion + heads)."""
        return (
            list(self.fusion.parameters())
            + list(self.shared_mlp.parameters())
            + list(self.prevalent_head.parameters())
            + list(self.incident_head.parameters())
            + list(self.onset_head.parameters())
            + ([self.log_residual_scale] if self.log_residual_scale is not None else [])
        )
