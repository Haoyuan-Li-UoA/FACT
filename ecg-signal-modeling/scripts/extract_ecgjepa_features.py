#!/usr/bin/env python3
"""Extract frozen ECG-JEPA encoder embeddings for UKB signal tasks.

ECG-JEPA (JEPA for 12-lead ECG, Kim 2024):
  - Input : (B, 8, 2500) — leads [I,II,III,aVR,aVL,aVF,V1,V2], 250Hz × 10s
  - Architecture: ViT-B (dim=768, depth=12, heads=16), CrossPattern Attention
  - Inference: encoder.representation(x) → (B, 768) mean-pool

Output: ecgjepa_ukb_signal_tasks.npz [eids, manifest_index, features(N,768)]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample
from tqdm.auto import tqdm

ROOT      = Path(__file__).resolve().parents[2]
JEPA_DIR  = ROOT / "ecg-signal-modeling" / "models" / "ecg_jepa"
sys.path.insert(0, str(JEPA_DIR))   # for ecg_jepa.py, models.py, pos_encoding.py


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",     default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache", default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--checkpoint",   default="ecg-signal-modeling/models/ecg_jepa/weights/ecg_jepa_random.pt")
    p.add_argument("--out",          default="ecg-signal-modeling/outputs/features/ecgjepa_ukb_signal_tasks.npz")
    p.add_argument("--batch-size",   type=int, default=64)
    p.add_argument("--limit",        type=int, default=0)
    p.add_argument("--device",       default="auto")
    p.add_argument("--dtype",        choices=["float16", "float32"], default="float16")
    return p.parse_args()


# ECG-JEPA uses first 8 leads: I, II, III, aVR, aVL, aVF, V1, V2
JEPA_LEADS = [0, 1, 2, 3, 4, 5, 6, 7]


def preprocess_ecgjepa(sig: np.ndarray, target_len: int = 2500) -> np.ndarray:
    """sig: (12, L) → (8, 2500) resampled + z-score per lead."""
    sig = sig[JEPA_LEADS, :]                              # (8, L)
    sig = resample(sig.astype(np.float32), target_len, axis=1)  # (8, 2500)
    mu  = sig.mean(axis=1, keepdims=True)
    sd  = sig.std(axis=1, keepdims=True) + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


def main():
    args   = parse_args()
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)

    print("Loading ECG-JEPA encoder ...", flush=True)
    from models import load_encoder
    encoder, embed_dim = load_encoder(str(ROOT / args.checkpoint))
    encoder.eval().to(device)
    print(f"  {sum(p.numel() for p in encoder.parameters())/1e6:.1f}M params  dim={embed_dim}  device={device}",
          flush=True)

    manifest  = pd.read_csv(ROOT / args.manifest)
    cache     = np.load(ROOT / args.signal_cache)
    signals   = cache["signals"]
    id2idx    = {int(e): i for i, e in enumerate(cache["ids"])}

    manifest["_cache_idx"] = manifest["eid"].map(id2idx)
    manifest = manifest.dropna(subset=["_cache_idx"])
    manifest["_cache_idx"] = manifest["_cache_idx"].astype(int)
    if args.limit:
        manifest = manifest.head(args.limit)
    manifest = manifest.reset_index(drop=True)
    print(f"  {len(manifest):,} samples to encode", flush=True)

    all_eids, all_midx, all_feats = [], [], []
    for start in tqdm(range(0, len(manifest), args.batch_size), desc="ECG-JEPA"):
        batch = manifest.iloc[start: start + args.batch_size]
        xs = [preprocess_ecgjepa(signals[int(r["_cache_idx"])].astype(np.float32))
              for _, r in batch.iterrows()]
        x = torch.from_numpy(np.stack(xs)).to(device)   # (B, 8, 2500)
        with torch.no_grad():
            feat = encoder.representation(x).cpu().numpy()  # (B, 768)
        all_feats.append(feat)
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
        {"model": "ecgjepa", "n": int(feat_arr.shape[0]),
         "feat_dim": int(feat_arr.shape[1]), "dtype": str(feat_arr.dtype)}, indent=2))
    print(f"Saved {feat_arr.shape} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
