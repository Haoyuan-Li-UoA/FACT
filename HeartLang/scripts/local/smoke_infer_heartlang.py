#!/usr/bin/env python3
"""Smoke-test HeartLang inference in the Peng_Thesis environment.

This verifies that the HeartLang code, checkpoint, and device path work. The
input here is a synthetic QRS-token sentence tensor with shape [B, 256, 96],
matching HeartLang's model input after QRSTokenizer preprocessing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
from timm import create_model

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import modeling_finetune  # noqa: F401 - registers HeartLang_finetune_base


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_backbone_checkpoint(
    model: torch.nn.Module, checkpoint_path: Path
) -> Tuple[int, int, int]:
    """Load pretraining weights into the classifier backbone.

    Official HeartLang pretraining checkpoints store ST_ECGFormer keys without
    the classifier wrapper's "backbone." prefix. The downstream classifier uses
    that wrapper, so we prefix matching backbone keys and skip lm_head/classifier
    keys whose shapes do not belong to the classifier.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model_state = model.state_dict()

    converted: Dict[str, torch.Tensor] = {}
    skipped = 0
    for key, value in state.items():
        candidates = (key, f"backbone.{key}")
        loaded = False
        for candidate in candidates:
            if candidate in model_state and model_state[candidate].shape == value.shape:
                converted[candidate] = value
                loaded = True
                break
        if not loaded:
            skipped += 1

    missing, unexpected = model.load_state_dict(converted, strict=False)
    return len(converted), len(missing), skipped + len(unexpected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test HeartLang inference")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/heartlang_base/checkpoint-200.pth",
        help="Path to HeartLang pretraining checkpoint",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-classes", type=int, default=19)
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Run with random weights instead of loading a checkpoint",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = REPO_ROOT / checkpoint_path

    device = resolve_device(args.device)
    model = create_model("HeartLang_finetune_base", num_classes=args.num_classes)

    loaded = missing = skipped = 0
    if not args.no_checkpoint:
        loaded, missing, skipped = load_backbone_checkpoint(model, checkpoint_path)

    model.to(device)
    model.eval()

    x = torch.randn(args.batch_size, 256, 96, device=device)
    in_chan = (torch.arange(256, device=device) % 12).unsqueeze(0).repeat(args.batch_size, 1)
    in_time = (torch.arange(256, device=device) % 10).unsqueeze(0).repeat(args.batch_size, 1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        tokens = model.backbone(
            x,
            in_chan_matrix=in_chan,
            in_time_matrix=in_time,
            return_all_tokens=True,
        )
        logits = model(x, in_chan_matrix=in_chan, in_time_matrix=in_time)

    print(f"device: {device}")
    print(f"checkpoint: {checkpoint_path if not args.no_checkpoint else 'random init'}")
    print(f"loaded_tensors: {loaded}")
    print(f"missing_after_partial_load: {missing}")
    print(f"skipped_or_unexpected_tensors: {skipped}")
    print(f"input_shape: {tuple(x.shape)}")
    print(f"token_shape: {tuple(tokens.shape)}")
    print(f"logits_shape: {tuple(logits.shape)}")
    print(f"logits_sample: {logits[0, : min(5, logits.shape[1])].detach().cpu().tolist()}")
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / 1024**2
        print(f"cuda_peak_allocated_mib: {allocated:.1f}")


if __name__ == "__main__":
    main()
