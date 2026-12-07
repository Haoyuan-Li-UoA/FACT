#!/usr/bin/env python3
"""Extract frozen ST-MEM embeddings for UKB signal tasks.

ST-MEM encoder: ViT-B/75, seq_len=2250 (250Hz × 9s), 12 leads → (768,)
Input : ukb_raw_signal_500hz_cache.npz  signals (N, 12, 500)
Output: stmem_base_ukb_signal_tasks.npz [eids, manifest_index, features(N,768)]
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

ROOT = Path(__file__).resolve().parents[2]
STMEM_SRC = ROOT / "ecg-signal-modeling" / "models" / "stmem" / "src"
sys.path.insert(0, str(STMEM_SRC))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",     default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache", default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--checkpoint",   default="ecg-signal-modeling/models/stmem/encoder.pth")
    p.add_argument("--out",          default="ecg-signal-modeling/outputs/features/stmem_base_ukb_signal_tasks.npz")
    p.add_argument("--batch-size",   type=int, default=64)
    p.add_argument("--limit",        type=int, default=0)
    p.add_argument("--device",       default="auto")
    p.add_argument("--dtype",        choices=["float16", "float32"], default="float16")
    return p.parse_args()


def preprocess_stmem(sig: np.ndarray, target_len: int = 2250) -> np.ndarray:
    """sig: (12, L) → (12, 2250) resampled + standardized."""
    sig = resample(sig.astype(np.float32), target_len, axis=1)  # (12, 2250)
    # Standardize across time and lead axes (as in ST-MEM train config)
    mu = sig.mean()
    sd = sig.std() + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


def main():
    args = parse_args()
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)

    # Load ST-MEM encoder
    print("Loading ST-MEM encoder ...", flush=True)
    from models.encoder.st_mem_vit import ST_MEM_ViT
    ck  = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]["model"]    # seq_len=2250, patch_size=75, num_leads=12
    encoder = ST_MEM_ViT(
        seq_len=cfg["seq_len"], patch_size=cfg["patch_size"], num_leads=cfg["num_leads"],
        width=768, depth=12, mlp_dim=3072, heads=12, qkv_bias=True
    )
    # Checkpoint keys are the encoder weights directly (no encoder.* prefix)
    state = {k: v for k, v in ck["model"].items()
             if not k.startswith(("to_decoder_embedding", "mask_embedding", "decoder_"))}
    encoder.load_state_dict(state, strict=False)
    encoder.eval().to(device)
    print(f"  {sum(p.numel() for p in encoder.parameters())/1e6:.1f}M params  device={device}", flush=True)

    # Load manifest + signal cache
    manifest  = pd.read_csv(ROOT / args.manifest)
    cache     = np.load(ROOT / args.signal_cache)
    signals   = cache["signals"]
    cache_ids = cache["ids"]
    id2idx    = {int(e): i for i, e in enumerate(cache_ids)}

    manifest["_cache_idx"] = manifest["eid"].map(id2idx)
    manifest = manifest.dropna(subset=["_cache_idx"])
    manifest["_cache_idx"] = manifest["_cache_idx"].astype(int)
    if args.limit:
        manifest = manifest.head(args.limit)
    manifest = manifest.reset_index(drop=True)
    print(f"  {len(manifest):,} samples to encode", flush=True)

    all_eids, all_midx, all_feats = [], [], []
    for start in tqdm(range(0, len(manifest), args.batch_size), desc="ST-MEM"):
        batch = manifest.iloc[start: start + args.batch_size]
        xs = []
        for _, row in batch.iterrows():
            sig = signals[int(row["_cache_idx"])].astype(np.float32)
            xs.append(preprocess_stmem(sig))
        x = torch.from_numpy(np.stack(xs)).to(device)      # (B, 12, 2250)
        with torch.no_grad():
            feat = encoder(x).cpu().numpy()                 # (B, 768)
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
    summary = {"model": "stmem_base", "n": int(feat_arr.shape[0]),
               "feat_dim": int(feat_arr.shape[1]), "dtype": str(feat_arr.dtype)}
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {feat_arr.shape} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
