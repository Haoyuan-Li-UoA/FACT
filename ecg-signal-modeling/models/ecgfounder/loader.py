#!/usr/bin/env python3
"""Local ECGFounder deployment helpers.

The Hugging Face repository provides checkpoints only. The model definition is
loaded from the official ECGFounder GitHub implementation stored under
`ecg-signal-modeling/external/ECGFounder`.
"""

from __future__ import annotations

import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


LEADS_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT_ROOT = DEFAULT_ROOT.parent
DEFAULT_EXTERNAL_DIR = DEFAULT_PROJECT_ROOT / "ECGFounder"
DEFAULT_CHECKPOINT_DIR = DEFAULT_ROOT / "checkpoints" / "ecgfounder"


def _import_official_net1d(external_dir: Path = DEFAULT_EXTERNAL_DIR):
    external_dir = external_dir.resolve()
    if not (external_dir / "net1d.py").exists():
        raise FileNotFoundError(f"Missing official ECGFounder net1d.py: {external_dir}")
    if str(external_dir) not in sys.path:
        sys.path.insert(0, str(external_dir))
    from net1d import Net1D  # type: ignore

    return Net1D


def _checkpoint_path(lead_mode: str, checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR) -> Path:
    if lead_mode == "12lead":
        name = "12_lead_ECGFounder.pth"
    elif lead_mode == "1lead":
        name = "1_lead_ECGFounder.pth"
    else:
        raise ValueError("lead_mode must be '12lead' or '1lead'")
    path = checkpoint_dir / name
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _build_net(lead_mode: str, n_classes: int = 150, return_features: bool = True, external_dir: Path = DEFAULT_EXTERNAL_DIR):
    in_channels = 12 if lead_mode == "12lead" else 1
    Net1D = _import_official_net1d(external_dir)
    return Net1D(
        in_channels=in_channels,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=n_classes,
        return_features=return_features,
    )


class ECGFounderEncoder(nn.Module):
    """ECGFounder feature encoder.

    Forward returns 1024-dimensional features by default. If
    `return_logits=True`, it returns `(logits, features)`.
    """

    def __init__(
        self,
        lead_mode: str,
        checkpoint_path: Path | None = None,
        checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
        external_dir: Path = DEFAULT_EXTERNAL_DIR,
        n_classes: int = 150,
        freeze: bool = True,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if lead_mode not in {"12lead", "1lead"}:
            raise ValueError("lead_mode must be '12lead' or '1lead'")
        self.lead_mode = lead_mode
        self.n_leads = 12 if lead_mode == "12lead" else 1
        self.n_classes = n_classes
        self.model = _build_net(lead_mode, n_classes=n_classes, return_features=True, external_dir=external_dir)
        ckpt = checkpoint_path or _checkpoint_path(lead_mode, checkpoint_dir)
        try:
            checkpoint = torch.load(ckpt, map_location=device, weights_only=True)
        except pickle.UnpicklingError:
            # Official ECGFounder checkpoints contain NumPy scalar pickle
            # metadata. Fall back only for this trusted local checkpoint.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)
        load_result = self.model.load_state_dict(state_dict, strict=False)
        self.load_missing_keys = list(load_result.missing_keys)
        self.load_unexpected_keys = list(load_result.unexpected_keys)
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        self.model.to(device)
        self.model.eval()

    @property
    def feature_dim(self) -> int:
        return int(self.model.dense.in_features)

    def forward(self, x: torch.Tensor, return_logits: bool = False):
        logits, features = self.model(x)
        if return_logits:
            return logits, features
        return features

    def forward_tokens(self, x: torch.Tensor, return_logits: bool = False):
        """Return final temporal tokens from ECGFounder.

        ECGFounder is a 1D residual network, so its "patches" are the final
        temporal feature map positions. For a 10s, 5000-sample ECG this is
        typically about 20 tokens, each 1024-dimensional.
        """
        net = self.model
        out = net.first_conv(x)
        if net.use_bn:
            out = net.first_bn(out)
        out = net.first_activation(out)
        for stage in net.stage_list:
            out = stage(out)
        features = out.mean(-1)
        logits = net.dense(features)
        tokens = out.transpose(1, 2).contiguous()
        if return_logits:
            return logits, features, tokens
        return features, tokens


def load_ecgfounder(
    lead_mode: str,
    device: str | torch.device = "cpu",
    freeze: bool = True,
    n_classes: int = 150,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    external_dir: Path = DEFAULT_EXTERNAL_DIR,
) -> ECGFounderEncoder:
    return ECGFounderEncoder(
        lead_mode=lead_mode,
        checkpoint_dir=checkpoint_dir,
        external_dir=external_dir,
        n_classes=n_classes,
        freeze=freeze,
        device=device,
    )


def _resample_linear(signal: np.ndarray, target_length: int) -> np.ndarray:
    if signal.shape[-1] == target_length:
        return signal.astype(np.float32, copy=False)
    old_x = np.linspace(0.0, 1.0, signal.shape[-1], dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, target_length, dtype=np.float32)
    return np.vstack([np.interp(new_x, old_x, lead).astype(np.float32) for lead in signal])


def preprocess_ecg_signal(
    signal: np.ndarray,
    lead_mode: str,
    target_length: int = 5000,
    zscore: bool = True,
    lead_index_for_1lead: int = 0,
) -> np.ndarray:
    """Prepare one ECG signal for ECGFounder.

    Args:
        signal: ECG array shaped `[12, L]`, `[1, L]`, or `[L]`.
        lead_mode: `12lead` or `1lead`.
        target_length: ECGFounder config uses 5000 samples for 10s at 500Hz.
        zscore: Apply global z-score normalization as in the official dataset.
        lead_index_for_1lead: Which lead to take from a 12-lead input for the
            1-lead model. Default is lead I.

    Returns:
        float32 array shaped `[C, target_length]`.
    """
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D ECG signal, got shape {arr.shape}")
    if lead_mode == "12lead":
        if arr.shape[0] != 12:
            raise ValueError(f"12lead mode expects 12 channels, got {arr.shape[0]}")
    elif lead_mode == "1lead":
        if arr.shape[0] == 12:
            arr = arr[lead_index_for_1lead : lead_index_for_1lead + 1]
        elif arr.shape[0] != 1:
            raise ValueError(f"1lead mode expects 1 or 12 channels, got {arr.shape[0]}")
    else:
        raise ValueError("lead_mode must be '12lead' or '1lead'")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = _resample_linear(arr, target_length)
    if zscore:
        arr = (arr - arr.mean()) / (arr.std() + 1e-8)
    return arr.astype(np.float32, copy=False)
