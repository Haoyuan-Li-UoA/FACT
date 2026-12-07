#!/usr/bin/env python3
"""Extract frozen HuBERT-ECG embeddings for UKB signal tasks.

Input : ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz
        signals shape (N, 12, 500) at ~50 Hz (upsampled to 500 Hz × 10 s = 5000 → concat → 60000)
Output: hubert_ecg_base_ukb_signal_tasks.npz  [eids, manifest_index, features(N,768)]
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
MODEL_DIR = ROOT / "ecg-signal-modeling" / "models" / "hubert_ecg"
sys.path.insert(0, str(MODEL_DIR / "checkpoint"))
sys.path.insert(0, str(MODEL_DIR / "src"))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",    default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache",default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--out",         default="ecg-signal-modeling/outputs/features/hubert_ecg_base_ukb_signal_tasks.npz")
    p.add_argument("--batch-size",  type=int, default=32)
    p.add_argument("--limit",       type=int, default=0)
    p.add_argument("--device",      default="auto")
    p.add_argument("--dtype",       choices=["float16", "float32"], default="float16")
    return p.parse_args()


def upsample_signal(sig: np.ndarray, target_len: int = 5000) -> np.ndarray:
    """Resample (12, L) → (12, target_len) using scipy.signal.resample."""
    return resample(sig.astype(np.float32), target_len, axis=1)


def preprocess_hubert(sig: np.ndarray) -> np.ndarray:
    """sig: (12, L) → flat (60000,) normalized, ready for HuBERT-ECG input."""
    sig = upsample_signal(sig, target_len=5000)
    # z-score per lead
    mu = sig.mean(axis=1, keepdims=True)
    sd = sig.std(axis=1, keepdims=True) + 1e-8
    sig = (sig - mu) / sd
    return sig.reshape(-1).astype(np.float32)   # (60000,)


def main():
    args = parse_args()
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)

    # Load model
    from transformers import AutoModel
    print("Loading HuBERT-ECG base ...", flush=True)
    model = AutoModel.from_pretrained(str(MODEL_DIR / "checkpoint"), trust_remote_code=True)
    model.eval().to(device)
    print(f"  {sum(p.numel() for p in model.parameters())/1e6:.1f}M params  device={device}", flush=True)

    # Load manifest + signal cache
    manifest = pd.read_csv(ROOT / args.manifest)
    cache    = np.load(ROOT / args.signal_cache)
    signals  = cache["signals"]         # (N_cache, 12, 500) float16
    cache_ids = cache["ids"]            # (N_cache,) eid
    id2idx   = {int(e): i for i, e in enumerate(cache_ids)}

    # Filter manifest to rows that exist in cache
    manifest["_cache_idx"] = manifest["eid"].map(id2idx)
    manifest = manifest.dropna(subset=["_cache_idx"])
    manifest["_cache_idx"] = manifest["_cache_idx"].astype(int)
    if args.limit:
        manifest = manifest.head(args.limit)
    manifest = manifest.reset_index(drop=True)
    print(f"  {len(manifest):,} samples to encode", flush=True)

    all_eids, all_midx, all_feats = [], [], []
    for start in tqdm(range(0, len(manifest), args.batch_size), desc="HuBERT-ECG"):
        batch = manifest.iloc[start: start + args.batch_size]
        xs = []
        for _, row in batch.iterrows():
            sig = signals[int(row["_cache_idx"])].astype(np.float32)   # (12, 500)
            xs.append(preprocess_hubert(sig))
        x = torch.from_numpy(np.stack(xs)).to(device)                  # (B, 60000)
        with torch.no_grad():
            out  = model(x)
            feat = out.last_hidden_state.mean(dim=1).cpu().numpy()      # (B, 768)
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
    summary = {"model": "hubert_ecg_base", "n": int(feat_arr.shape[0]),
               "feat_dim": int(feat_arr.shape[1]), "dtype": str(feat_arr.dtype)}
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {feat_arr.shape} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
