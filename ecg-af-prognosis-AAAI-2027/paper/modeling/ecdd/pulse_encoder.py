# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-ECG" -- wraps the frozen PULSE ECG-image
#                 encoder E_ecg (patch_dim=1024, 14x14=196-patch CLIP-ViT
#                 grid) referenced throughout Table 1/3's ECG columns.
# Included as an import dependency of 04_prognosis_branch_t3/
# train_code15_image_patch_prognosis.py (CLIP_VIT_ID, ECGPulseEncoder). Not
# independently re-run end-to-end in ../../DEPLOYMENT.md's smoke test: doing
# so requires downloading the ~14GB PULSE-7B checkpoint, out of scope for
# that pass; see DEPLOYMENT.md for exactly what was and was not exercised.
# =============================================================================
"""PULSE-7B vision tower extractor and ECG encoder components."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor


_PULSE_VT_PREFIX = "model.vision_tower.vision_tower."
_PULSE_PROJ_PREFIX = "model.mm_projector."
CLIP_VIT_ID = "__FACT_ROOT__/external_data/model_cache/CLIP"
VISION_DIM = 1024


def load_pulse_vision_tower(
    pulse_path: str | Path,
    device: str | torch.device = "cpu",
) -> CLIPVisionModel:
    """Load PULSE vision tower weights from safetensors into a CLIPVisionModel.

    Reads only the vision-tower shards (≈600 MB), never instantiates the 7B LLM.
    """
    from safetensors import safe_open

    pulse_path = Path(pulse_path)
    idx = json.loads((pulse_path / "model.safetensors.index.json").read_text())

    # Map: stripped_key → (shard_file, original_key)
    key_map: dict[str, tuple[str, str]] = {}
    for orig_key, shard in idx["weight_map"].items():
        if orig_key.startswith(_PULSE_VT_PREFIX):
            stripped = orig_key[len(_PULSE_VT_PREFIX):]
            key_map[stripped] = (shard, orig_key)

    # Which shards do we actually need?
    needed_shards: set[str] = {shard for shard, _ in key_map.values()}

    clip = CLIPVisionModel.from_pretrained(CLIP_VIT_ID)
    state: dict[str, torch.Tensor] = {}
    for shard in sorted(needed_shards):
        with safe_open(pulse_path / shard, framework="pt", device="cpu") as f:
            for stripped, (s, _) in key_map.items():
                if s == shard:
                    state[stripped] = f.get_tensor(key_map[stripped][1])

    missing, unexpected = clip.load_state_dict(state, strict=False)
    if missing:
        print(f"[pulse] vision tower missing keys ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"[pulse] vision tower unexpected keys ({len(unexpected)}): {unexpected[:5]}")
    return clip.to(device)


class ECGPulseEncoder(nn.Module):
    """Frozen PULSE vision tower + trainable linear projection.

    Input : batch of preprocessed images (B, 3, 336, 336), fp32
    Output: (B, proj_dim) global ECG embedding
    """

    def __init__(
        self,
        pulse_path: str | Path,
        proj_dim: int = 512,
        freeze_vit: bool = True,
    ) -> None:
        super().__init__()
        self.vit = load_pulse_vision_tower(pulse_path)
        if freeze_vit:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        self.proj = nn.Sequential(
            nn.Linear(VISION_DIM, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.proj_dim = proj_dim

    def encode_raw(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw ViT hidden states without projection.

        Returns:
            cls:     (B, 1024) — CLS token
            patches: (B, 196, 1024) — patch tokens (no CLS)
        """
        with torch.set_grad_enabled(not all(not p.requires_grad for p in self.vit.parameters())):
            out = self.vit(pixel_values=pixel_values)
        hidden = out.last_hidden_state  # (B, 197, 1024)
        return hidden[:, 0, :], hidden[:, 1:, :]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: (B, 3, 336, 336)
        cls, _ = self.encode_raw(pixel_values)
        return self.proj(cls.to(next(self.proj.parameters()).dtype))  # (B, proj_dim)


class ECGMultiTaskHead(nn.Module):
    """Prevalent / incident / onset-bin heads for AF and IHD, matching clinical model."""

    def __init__(
        self,
        in_dim: int,
        n_diseases: int = 2,
        n_onset_bins: int = 5,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_diseases = n_diseases
        self.n_onset_bins = n_onset_bins

        hidden = max(in_dim // 2, 64)
        self.shared_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.prevalent_head = nn.Linear(hidden, n_diseases)
        self.incident_head = nn.Linear(hidden, n_diseases)
        self.onset_head = nn.Linear(hidden, n_diseases * n_onset_bins)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared_mlp(z)
        return {
            "prevalent_logits": self.prevalent_head(h),                         # (B, D)
            "incident_logits": self.incident_head(h),                            # (B, D)
            "onset_logits": self.onset_head(h).view(-1, self.n_diseases, self.n_onset_bins),  # (B, D, K)
        }
