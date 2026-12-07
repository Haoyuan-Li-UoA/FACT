#!/usr/bin/env python3
"""Smoke test local ECGFounder 12-lead and 1-lead deployments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))

from ecgfounder import load_ecgfounder, preprocess_ecg_signal  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--sample-shard",
        type=Path,
        default=ROOT / "outputs" / "signal_data" / "ukb" / "shards" / "ukb_signals_00000.npz",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shard = np.load(args.sample_shard, allow_pickle=True)
    signal_12 = shard["signals"][0]
    record_id = str(shard["ids"][0])

    x12 = preprocess_ecg_signal(signal_12, "12lead")
    x1 = preprocess_ecg_signal(signal_12, "1lead")

    device = torch.device(args.device)
    model12 = load_ecgfounder("12lead", device=device, freeze=True)
    model1 = load_ecgfounder("1lead", device=device, freeze=True)

    with torch.no_grad():
        logits12, features12 = model12(torch.from_numpy(x12[None]).to(device), return_logits=True)
        logits1, features1 = model1(torch.from_numpy(x1[None]).to(device), return_logits=True)

    report = {
        "sample_record_id": record_id,
        "device": str(device),
        "input_12lead_shape": list(x12.shape),
        "input_1lead_shape": list(x1.shape),
        "model_12lead": {
            "feature_shape": list(features12.shape),
            "logit_shape": list(logits12.shape),
            "feature_dim": model12.feature_dim,
            "missing_keys": model12.load_missing_keys,
            "unexpected_keys": model12.load_unexpected_keys,
        },
        "model_1lead": {
            "feature_shape": list(features1.shape),
            "logit_shape": list(logits1.shape),
            "feature_dim": model1.feature_dim,
            "missing_keys": model1.load_missing_keys,
            "unexpected_keys": model1.load_unexpected_keys,
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
