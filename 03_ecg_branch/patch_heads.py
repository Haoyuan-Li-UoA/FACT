# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-ECG" paragraph.
#   - PulsePatchCNNMultiTaskHead(n_conv_layers=2) is the "PULSE full-patch
#     CNN2" model named in Table 1 and Table 3: 2 residual 2D-conv blocks
#     (256 channels) over the frozen PULSE/CLIP-ViT 14x14 patch grid, with
#     mean/max/attention pooling (+ optional CLS) implementing g_ecg^s.
#   - The general PulsePatchMultiTaskHead family (this module) is instantiated
#     once per task; the prognosis branch (E_ecg^prog) additionally receives
#     CODE-15%-pretrained weights via 04_prognosis_branch_t3/.
# Produces      : h_i^ecg -> p_ecg,i^s for every FACT-ECG row of Table 1/3.
# Checklist ref : 4.13 (cnn_channels=256, n_conv_layers=2, dropout=0.15).
# =============================================================================
"""Heads that consume full PULSE/CLIP patch embeddings instead of CLS only."""
from __future__ import annotations

import torch
import torch.nn as nn


def infer_square_grid(n_tokens: int) -> int:
    side = int(n_tokens ** 0.5)
    if side * side != n_tokens:
        raise ValueError(f"Expected square patch grid, got n_tokens={n_tokens}")
    return side


class ConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DepthwiseConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.10) -> None:
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PulsePatchCNNMultiTaskHead(nn.Module):
    """6-layer CNN + MLP head over PULSE patch tokens.

    Inputs:
        cls:     (B, 1024)
        patches: (B, 196, 1024), corresponding to a 14x14 CLIP-ViT token grid

    This keeps local ECG morphology information that is discarded by CLS-only
    pooling while still using PULSE as the frozen image encoder.
    """

    def __init__(
        self,
        patch_dim: int = 1024,
        cnn_channels: int = 256,
        n_conv_layers: int = 6,
        mlp_hidden: int = 256,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.15,
        use_cls: bool = True,
    ) -> None:
        super().__init__()
        self.n_diseases = int(n_diseases)
        self.n_onset_bins = int(n_onset_bins)
        self.use_cls = bool(use_cls)

        self.patch_proj = nn.Sequential(
            nn.Linear(patch_dim, cnn_channels),
            nn.LayerNorm(cnn_channels),
            nn.GELU(),
        )
        self.cnn = nn.Sequential(*[ConvBlock(cnn_channels, dropout=dropout) for _ in range(n_conv_layers)])
        self.attn_pool = nn.Sequential(
            nn.Linear(cnn_channels, cnn_channels // 2),
            nn.Tanh(),
            nn.Linear(cnn_channels // 2, 1),
        )
        self.cls_proj = nn.Sequential(
            nn.Linear(patch_dim, cnn_channels),
            nn.LayerNorm(cnn_channels),
            nn.GELU(),
        )

        pooled_dim = cnn_channels * 3 + (cnn_channels if self.use_cls else 0)
        self.shared = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, mlp_hidden),
            nn.GELU(),
            nn.LayerNorm(mlp_hidden),
            nn.Dropout(dropout),
        )
        self.prevalent_head = nn.Linear(mlp_hidden, n_diseases)
        self.incident_head = nn.Linear(mlp_hidden, n_diseases)
        self.onset_head = nn.Linear(mlp_hidden, n_diseases * n_onset_bins)

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(cls, patches)
        return {
            "prevalent_logits": self.prevalent_head(h),
            "incident_logits": self.incident_head(h),
            "onset_logits": self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins),
        }

    def encode(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        bsz = patches.shape[0]
        side = infer_square_grid(patches.shape[1])
        x = self.patch_proj(patches)  # (B, 196, C)
        x2d = x.transpose(1, 2).reshape(bsz, -1, side, side)
        x2d = self.cnn(x2d)
        tokens = x2d.flatten(2).transpose(1, 2)  # (B, 196, C)

        mean_pool = tokens.mean(dim=1)
        max_pool = tokens.amax(dim=1)
        attn = torch.softmax(self.attn_pool(tokens).squeeze(-1), dim=1)
        attn_pool = (tokens * attn.unsqueeze(-1)).sum(dim=1)

        parts = [mean_pool, max_pool, attn_pool]
        if self.use_cls:
            parts.append(self.cls_proj(cls))
        return self.shared(torch.cat(parts, dim=-1))


class PulsePatchMultiScaleCNNMultiTaskHead(nn.Module):
    """Multi-scale 2D CNN head over the full PULSE patch grid.

    The plain CNN head pools all patches after local convolution. This version
    keeps three ECG-relevant summaries: global morphology, row-wise summaries,
    and column-wise summaries. It is still lightweight enough for the cached
    24x24x1024 embeddings, but uses the full token map more aggressively than
    CLS/mean pooling.
    """

    def __init__(
        self,
        patch_dim: int = 1024,
        cnn_channels: int = 256,
        n_conv_layers: int = 3,
        mlp_hidden: int = 256,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.15,
        use_cls: bool = True,
    ) -> None:
        super().__init__()
        self.n_diseases = int(n_diseases)
        self.n_onset_bins = int(n_onset_bins)
        self.use_cls = bool(use_cls)
        self.patch_proj = nn.Sequential(
            nn.Linear(patch_dim, cnn_channels),
            nn.LayerNorm(cnn_channels),
            nn.GELU(),
        )
        blocks = []
        for i in range(n_conv_layers):
            if i % 3 == 0:
                blocks.append(DepthwiseConvBlock(cnn_channels, kernel_size=3, dilation=1, dropout=dropout))
            elif i % 3 == 1:
                blocks.append(DepthwiseConvBlock(cnn_channels, kernel_size=5, dilation=1, dropout=dropout))
            else:
                blocks.append(DepthwiseConvBlock(cnn_channels, kernel_size=3, dilation=2, dropout=dropout))
        self.cnn = nn.Sequential(*blocks)
        self.global_attn = nn.Sequential(nn.Linear(cnn_channels, cnn_channels // 2), nn.Tanh(), nn.Linear(cnn_channels // 2, 1))
        self.row_attn = nn.Sequential(nn.Linear(cnn_channels, cnn_channels // 2), nn.Tanh(), nn.Linear(cnn_channels // 2, 1))
        self.col_attn = nn.Sequential(nn.Linear(cnn_channels, cnn_channels // 2), nn.Tanh(), nn.Linear(cnn_channels // 2, 1))
        self.cls_proj = nn.Sequential(nn.Linear(patch_dim, cnn_channels), nn.LayerNorm(cnn_channels), nn.GELU())
        pooled_dim = cnn_channels * 7 + (cnn_channels if self.use_cls else 0)
        self.shared = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, mlp_hidden),
            nn.GELU(),
            nn.LayerNorm(mlp_hidden),
            nn.Dropout(dropout),
        )
        self.prevalent_head = nn.Linear(mlp_hidden, n_diseases)
        self.incident_head = nn.Linear(mlp_hidden, n_diseases)
        self.onset_head = nn.Linear(mlp_hidden, n_diseases * n_onset_bins)

    def encode(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        bsz = patches.shape[0]
        side = infer_square_grid(patches.shape[1])
        x = self.patch_proj(patches)
        x2d = x.transpose(1, 2).reshape(bsz, -1, side, side)
        x2d = self.cnn(x2d)
        tokens = x2d.flatten(2).transpose(1, 2)

        global_mean = tokens.mean(dim=1)
        global_max = tokens.amax(dim=1)
        g_attn = torch.softmax(self.global_attn(tokens).squeeze(-1), dim=1)
        global_attn = (tokens * g_attn.unsqueeze(-1)).sum(dim=1)

        grid = x2d.permute(0, 2, 3, 1)
        row_tokens = grid.mean(dim=2)
        col_tokens = grid.mean(dim=1)
        r_attn = torch.softmax(self.row_attn(row_tokens).squeeze(-1), dim=1)
        c_attn = torch.softmax(self.col_attn(col_tokens).squeeze(-1), dim=1)
        row_pool = (row_tokens * r_attn.unsqueeze(-1)).sum(dim=1)
        col_pool = (col_tokens * c_attn.unsqueeze(-1)).sum(dim=1)
        row_col_mean = torch.cat([row_tokens.mean(dim=1), col_tokens.mean(dim=1)], dim=-1)

        parts = [global_mean, global_max, global_attn, row_pool, col_pool, row_col_mean]
        if self.use_cls:
            parts.append(self.cls_proj(cls))
        return self.shared(torch.cat(parts, dim=-1))

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(cls, patches)
        return {
            "prevalent_logits": self.prevalent_head(h),
            "incident_logits": self.incident_head(h),
            "onset_logits": self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins),
        }


class PulsePatchAttentionMultiTaskHead(nn.Module):
    """Learned-query attention pooling over PULSE patch tokens."""

    def __init__(
        self,
        patch_dim: int = 1024,
        token_dim: int = 256,
        n_queries: int = 4,
        mlp_hidden: int = 256,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.15,
        use_cls: bool = True,
    ) -> None:
        super().__init__()
        self.n_diseases = int(n_diseases)
        self.n_onset_bins = int(n_onset_bins)
        self.use_cls = bool(use_cls)
        self.patch_proj = nn.Sequential(nn.Linear(patch_dim, token_dim), nn.LayerNorm(token_dim), nn.GELU())
        self.query = nn.Parameter(torch.randn(n_queries, token_dim) * 0.02)
        self.cls_proj = nn.Sequential(nn.Linear(patch_dim, token_dim), nn.LayerNorm(token_dim), nn.GELU())
        pooled_dim = token_dim * n_queries + (token_dim if self.use_cls else 0)
        self.shared = nn.Sequential(nn.Dropout(dropout), nn.Linear(pooled_dim, mlp_hidden), nn.GELU(), nn.LayerNorm(mlp_hidden))
        self.prevalent_head = nn.Linear(mlp_hidden, n_diseases)
        self.incident_head = nn.Linear(mlp_hidden, n_diseases)
        self.onset_head = nn.Linear(mlp_hidden, n_diseases * n_onset_bins)

    def encode(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_proj(patches)
        q = self.query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        attn = torch.softmax(q @ tokens.transpose(1, 2) / (tokens.shape[-1] ** 0.5), dim=-1)
        pooled = (attn @ tokens).flatten(1)
        if self.use_cls:
            pooled = torch.cat([pooled, self.cls_proj(cls)], dim=-1)
        return self.shared(pooled)

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(cls, patches)
        return {
            "prevalent_logits": self.prevalent_head(h),
            "incident_logits": self.incident_head(h),
            "onset_logits": self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins),
        }


class PulsePatchTransformerMultiTaskHead(nn.Module):
    """Tiny transformer pooling head over patch tokens."""

    def __init__(
        self,
        patch_dim: int = 1024,
        token_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        mlp_hidden: int = 256,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.15,
        max_tokens: int = 1024,
        use_cls: bool = True,
    ) -> None:
        super().__init__()
        self.n_diseases = int(n_diseases)
        self.n_onset_bins = int(n_onset_bins)
        self.use_cls = bool(use_cls)
        self.patch_proj = nn.Linear(patch_dim, token_dim)
        self.cls_proj = nn.Linear(patch_dim, token_dim)
        self.pool_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.pos = nn.Parameter(torch.zeros(1, max_tokens + 2, token_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=token_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.shared = nn.Sequential(nn.LayerNorm(token_dim), nn.Dropout(dropout), nn.Linear(token_dim, mlp_hidden), nn.GELU(), nn.LayerNorm(mlp_hidden))
        self.prevalent_head = nn.Linear(mlp_hidden, n_diseases)
        self.incident_head = nn.Linear(mlp_hidden, n_diseases)
        self.onset_head = nn.Linear(mlp_hidden, n_diseases * n_onset_bins)

    def encode(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        pool_tok = self.pool_token.expand(patches.shape[0], -1, -1)
        toks = [pool_tok, self.patch_proj(patches)]
        if self.use_cls:
            toks.append(self.cls_proj(cls).unsqueeze(1))
        toks = torch.cat(toks, dim=1)
        if toks.shape[1] > self.pos.shape[1]:
            raise ValueError(f"Transformer positional table too short: tokens={toks.shape[1]}, max={self.pos.shape[1]}")
        toks = toks + self.pos[:, : toks.shape[1], :]
        return self.shared(self.encoder(toks)[:, 0])

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(cls, patches)
        return {
            "prevalent_logits": self.prevalent_head(h),
            "incident_logits": self.incident_head(h),
            "onset_logits": self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins),
        }


class PulsePatchLeadAwareMultiTaskHead(nn.Module):
    """Approximate 12-region lead-aware pooling over the 14x14 patch grid."""

    def __init__(
        self,
        patch_dim: int = 1024,
        token_dim: int = 256,
        mlp_hidden: int = 256,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.15,
        use_cls: bool = True,
    ) -> None:
        super().__init__()
        self.n_diseases = int(n_diseases)
        self.n_onset_bins = int(n_onset_bins)
        self.use_cls = bool(use_cls)
        self.patch_proj = nn.Sequential(nn.Linear(patch_dim, token_dim), nn.LayerNorm(token_dim), nn.GELU())
        self.cls_proj = nn.Sequential(nn.Linear(patch_dim, token_dim), nn.LayerNorm(token_dim), nn.GELU())
        self.region_attn = nn.Sequential(nn.Linear(token_dim, token_dim // 2), nn.Tanh(), nn.Linear(token_dim // 2, 1))
        pooled_dim = token_dim * 2 + (token_dim if self.use_cls else 0)
        self.shared = nn.Sequential(nn.Dropout(dropout), nn.Linear(pooled_dim, mlp_hidden), nn.GELU(), nn.LayerNorm(mlp_hidden))
        self.prevalent_head = nn.Linear(mlp_hidden, n_diseases)
        self.incident_head = nn.Linear(mlp_hidden, n_diseases)
        self.onset_head = nn.Linear(mlp_hidden, n_diseases * n_onset_bins)

    def encode(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        bsz = patches.shape[0]
        side = infer_square_grid(patches.shape[1])
        grid = self.patch_proj(patches).reshape(bsz, side, side, -1)
        regions = []
        row_edges = [0, round(side * 0.25), round(side * 0.50), round(side * 0.75), side]
        col_edges = [0, round(side / 3), round(side * 2 / 3), side]
        for r0, r1 in zip(row_edges[:-1], row_edges[1:]):
            for c0, c1 in zip(col_edges[:-1], col_edges[1:]):
                regions.append(grid[:, r0:r1, c0:c1, :].reshape(bsz, -1, grid.shape[-1]).mean(dim=1))
        lead_tokens = torch.stack(regions, dim=1)  # (B, 12, C)
        mean_pool = lead_tokens.mean(dim=1)
        attn = torch.softmax(self.region_attn(lead_tokens).squeeze(-1), dim=-1)
        attn_pool = (lead_tokens * attn.unsqueeze(-1)).sum(dim=1)
        parts = [mean_pool, attn_pool]
        if self.use_cls:
            parts.append(self.cls_proj(cls))
        return self.shared(torch.cat(parts, dim=-1))

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(cls, patches)
        return {
            "prevalent_logits": self.prevalent_head(h),
            "incident_logits": self.incident_head(h),
            "onset_logits": self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins),
        }


def build_patch_head(
    head_type: str,
    patch_dim: int = 1024,
    cnn_channels: int = 256,
    n_conv_layers: int = 6,
    mlp_hidden: int = 256,
    n_diseases: int = 2,
    n_onset_bins: int = 5,
    dropout: float = 0.15,
    use_cls: bool = True,
    n_queries: int = 4,
    transformer_layers: int = 2,
    transformer_heads: int = 4,
) -> nn.Module:
    head_type = head_type.lower()
    if head_type == "attention":
        return PulsePatchAttentionMultiTaskHead(patch_dim, cnn_channels, n_queries, mlp_hidden, n_diseases, n_onset_bins, dropout, use_cls)
    if head_type == "cnn":
        return PulsePatchCNNMultiTaskHead(patch_dim, cnn_channels, n_conv_layers, mlp_hidden, n_diseases, n_onset_bins, dropout, use_cls)
    if head_type in {"multiscale", "mscnn"}:
        return PulsePatchMultiScaleCNNMultiTaskHead(patch_dim, cnn_channels, n_conv_layers, mlp_hidden, n_diseases, n_onset_bins, dropout, use_cls)
    if head_type == "transformer":
        return PulsePatchTransformerMultiTaskHead(
            patch_dim, cnn_channels, transformer_layers, transformer_heads, mlp_hidden, n_diseases, n_onset_bins, dropout, use_cls=use_cls
        )
    if head_type == "lead":
        return PulsePatchLeadAwareMultiTaskHead(patch_dim, cnn_channels, mlp_hidden, n_diseases, n_onset_bins, dropout, use_cls)
    raise ValueError(f"Unknown patch head type: {head_type}")
