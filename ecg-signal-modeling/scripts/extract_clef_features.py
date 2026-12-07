#!/usr/bin/env python3
"""Extract frozen CLEF-Medium backbone embeddings for UKB signal tasks.

CLEF (Clinically-guided Contrastive Learning, Nokia Bell Labs 2025):
  - Training: single-lead ECG, 500Hz × 10s = 5000 samples
  - Architecture: Net1D-medium (ResNeXt1D style 1D CNN)
    filter_list=[64,160,160,400,400,1024,1024], groups_width=16, kernel_size=16
    use_bn=False, use_do=False
  - Output: out.mean(-1) → dense=Identity → (B, 1024)
  - Checkpoint: Lightning .ckpt, weights under "state_dict" key, prefix "backbone."
  - Multi-lead strategy: run each of 12 leads through → average → (B, 1024)

Output: clef_medium_ukb_signal_tasks.npz [eids, manifest_index, features(N,1024)]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import resample
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
CLEF_SRC = ROOT / "ecg-signal-modeling" / "models" / "clef_src"
sys.path.insert(0, str(CLEF_SRC))

from clef.baselines.models.CLEF import Net1D, create_net1d_by_size


def load_clef_medium(ckpt_path: str, device: torch.device) -> nn.Module:
    model = create_net1d_by_size(device=device, model_size="medium", in_channels=1)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    stripped = {k.replace("backbone.", "", 1): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(stripped, strict=False)
    print(f"  CLEF loaded: missing={len(missing)}, unexpected={len(unexpected)}")
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",     default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache", default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--checkpoint",   default="ecg-signal-modeling/models/clef/clef_medium.ckpt")
    p.add_argument("--out",          default="ecg-signal-modeling/outputs/features/clef_medium_ukb_signal_tasks.npz")
    p.add_argument("--batch-size",   type=int, default=64)
    p.add_argument("--limit",        type=int, default=0)
    p.add_argument("--device",       default="auto")
    p.add_argument("--dtype",        choices=["float16", "float32"], default="float16")
    return p.parse_args()


def preprocess_clef(sig: np.ndarray, target_len: int = 5000) -> np.ndarray:
    """sig: (12, L) → (12, target_len) resampled + z-score per lead."""
    sig = resample(sig.astype(np.float32), target_len, axis=1)
    mu = sig.mean(axis=1, keepdims=True)
    sd = sig.std(axis=1, keepdims=True) + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


def main():
    args = parse_args()
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)

    ckpt_path = str(ROOT / args.checkpoint)
    print(f"Loading CLEF-Medium from {ckpt_path} ...", flush=True)
    model = load_clef_medium(ckpt_path, device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  {n_params:.1f}M params  embed_dim=1024  device={device}", flush=True)

    manifest = pd.read_csv(ROOT / args.manifest)
    cache = np.load(ROOT / args.signal_cache)
    signals = cache["signals"]
    id2idx = {int(e): i for i, e in enumerate(cache["ids"])}

    manifest["_cache_idx"] = manifest["eid"].map(id2idx)
    manifest = manifest.dropna(subset=["_cache_idx"])
    manifest["_cache_idx"] = manifest["_cache_idx"].astype(int)
    if args.limit:
        manifest = manifest.head(args.limit)
    manifest = manifest.reset_index(drop=True)
    print(f"  {len(manifest):,} samples to encode", flush=True)

    all_eids, all_midx, all_feats = [], [], []
    for start in tqdm(range(0, len(manifest), args.batch_size), desc="CLEF-Medium"):
        batch = manifest.iloc[start: start + args.batch_size]
        B = len(batch)

        # Preprocess: (B, 12, 5000)
        xs = [preprocess_clef(signals[int(r["_cache_idx"])].astype(np.float32))
              for _, r in batch.iterrows()]
        x = torch.from_numpy(np.stack(xs)).to(device)  # (B, 12, 5000)

        # Run all 12 leads at once: reshape to (B*12, 1, 5000)
        x_flat = x.view(B * 12, 1, x.shape[-1])        # (B*12, 1, 5000)
        with torch.no_grad():
            feats_flat = model(x_flat)                   # (B*12, 1024)

        # Average over 12 leads
        feats = feats_flat.view(B, 12, -1).mean(dim=1)  # (B, 1024)
        all_feats.append(feats.cpu().numpy())
        all_eids.extend(batch["eid"].astype(int).tolist())
        all_midx.extend(batch.index.tolist())

    feat_arr = np.concatenate(all_feats, axis=0)
    if args.dtype == "float16":
        feat_arr = feat_arr.astype(np.float16)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path,
                        eids=np.array(all_eids, dtype=np.int64),
                        manifest_index=np.array(all_midx, dtype=np.int64),
                        features=feat_arr)
    out_path.with_suffix(".summary.json").write_text(json.dumps(
        {"model": "clef_medium", "n": int(feat_arr.shape[0]),
         "feat_dim": int(feat_arr.shape[1]), "dtype": str(feat_arr.dtype)}, indent=2))
    print(f"Saved {feat_arr.shape} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
