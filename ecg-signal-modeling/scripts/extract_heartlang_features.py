#!/usr/bin/env python3
"""Extract frozen HeartLang embeddings from cached QRS-token sentences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from timm import create_model
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
HEARTLANG_ROOT = ROOT / "HeartLang"
sys.path.insert(0, str(HEARTLANG_ROOT))

import modeling_finetune  # noqa: F401,E402 - registers HeartLang_finetune_base


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--qrs-dir", default="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks")
    p.add_argument("--checkpoint", default="HeartLang/checkpoints/heartlang_base/checkpoint-200.pth")
    p.add_argument("--out", default="ecg-signal-modeling/outputs/features/heartlang_base_ukb_signal_tasks.npz")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--pool", choices=["cls", "cls_meanmax"], default="cls_meanmax")
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_backbone_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> Tuple[int, int, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model_state = model.state_dict()
    converted: Dict[str, torch.Tensor] = {}
    skipped = 0
    for key, value in state.items():
        for candidate in (key, f"backbone.{key}"):
            if candidate in model_state and model_state[candidate].shape == value.shape:
                converted[candidate] = value
                break
        else:
            skipped += 1
    missing, unexpected = model.load_state_dict(converted, strict=False)
    return len(converted), len(missing), skipped + len(unexpected)


class QRSTokenDataset(Dataset):
    def __init__(self, qrs_dir: Path, limit: int = 0):
        self.qrs_dir = qrs_dir
        self.data = np.load(qrs_dir / "qrs_data.npy", mmap_mode="r")
        self.in_chans = np.load(qrs_dir / "qrs_in_chans.npy", mmap_mode="r")
        self.in_times = np.load(qrs_dir / "qrs_in_times.npy", mmap_mode="r")
        self.eids = np.load(qrs_dir / "eids.npy", mmap_mode="r")
        self.manifest_index = np.load(qrs_dir / "manifest_index.npy", mmap_mode="r")
        self.length = int(min(limit, len(self.eids))) if limit else int(len(self.eids))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        return (
            torch.as_tensor(np.array(self.data[idx], copy=True), dtype=torch.float32),
            torch.as_tensor(np.array(self.in_chans[idx], copy=True), dtype=torch.long),
            torch.as_tensor(np.array(self.in_times[idx], copy=True), dtype=torch.long),
            int(self.eids[idx]),
            int(self.manifest_index[idx]),
        )


def main() -> None:
    args = parse_args()
    device = device_from_arg(args.device)
    qrs_dir = ROOT / args.qrs_dir
    checkpoint = ROOT / args.checkpoint

    ds = QRSTokenDataset(qrs_dir, args.limit)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = create_model("HeartLang_finetune_base", num_classes=1)
    loaded, missing, skipped = load_backbone_checkpoint(model, checkpoint)
    model.to(device)
    model.eval()

    features = []
    eids = []
    manifest_indexes = []
    with torch.inference_mode():
        for qrs, in_chans, in_times, batch_eids, batch_manifest_indexes in tqdm(loader, desc="heartlang"):
            qrs = qrs.to(device, non_blocking=True)
            in_chans = in_chans.to(device, non_blocking=True)
            in_times = in_times.to(device, non_blocking=True)
            tokens = model.backbone(qrs, in_chan_matrix=in_chans, in_time_matrix=in_times, return_all_tokens=True)
            cls = tokens[:, 0]
            if args.pool == "cls":
                rep = cls
            else:
                qrs_tokens = tokens[:, 1:]
                rep = torch.cat([cls, qrs_tokens.mean(dim=1), qrs_tokens.max(dim=1).values], dim=1)
            features.append(rep.cpu().numpy())
            eids.extend([int(x) for x in batch_eids])
            manifest_indexes.extend([int(x) for x in batch_manifest_indexes])

    feat_arr = np.concatenate(features, axis=0)
    feat_arr = feat_arr.astype(np.float16 if args.dtype == "float16" else np.float32)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        eids=np.asarray(eids, dtype=np.int64),
        manifest_index=np.asarray(manifest_indexes, dtype=np.int64),
        features=feat_arr,
    )
    summary = {
        "out": str(out),
        "qrs_dir": str(qrs_dir),
        "checkpoint": str(checkpoint),
        "n": int(len(eids)),
        "feature_shape": list(feat_arr.shape),
        "dtype": args.dtype,
        "pool": args.pool,
        "device": str(device),
        "loaded_tensors": int(loaded),
        "missing_after_partial_load": int(missing),
        "skipped_or_unexpected_tensors": int(skipped),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
