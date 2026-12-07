#!/usr/bin/env python3
"""Extract frozen MERL ViT-Tiny ECG encoder embeddings for UKB signal tasks.

MERL (ICML 2024) ECG encoder: ViT-Tiny/50 (patch=50, dim=192, 12 blocks)
  - Input : (B, 12, 5000) — 12 leads × 5000 samples (500Hz × 10s)
  - Conv1d patch embedding: kernel=50, stride=50 → (B, 192, 100)
  - Positional encoding: (1, 100, 192) → mean-pool → (B, 192)

Output: merl_vit_ukb_signal_tasks.npz [eids, manifest_index, features(N,192)]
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

ROOT     = Path(__file__).resolve().parents[2]
MERL_SRC = ROOT / "ecg-signal-modeling" / "models" / "merl" / "src"
sys.path.insert(0, str(MERL_SRC / "finetune"))


# ── Minimal MERL ViT-Tiny encoder ────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=3, dim_head=64, dropout=0.):
        super().__init__()
        inner = heads * dim_head
        self.heads     = heads
        self.scale     = dim_head ** -0.5
        self.to_qkv    = nn.Linear(dim, inner * 3, bias=True)
        self.to_out    = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x):
        b, n, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.reshape(b, n, self.heads, -1).transpose(1, 2), qkv)
        dots = (q @ k.transpose(-2, -1)) * self.scale
        attn = dots.softmax(dim=-1)
        out  = (attn @ v).transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn   = fn

    def forward(self, x, **kw):
        return self.fn(self.norm(x), **kw)


class MERLViTEncoder(nn.Module):
    """ViT-Tiny ECG encoder used in MERL pretraining."""
    def __init__(self, seq_len=5000, patch_size=50, num_leads=12,
                 dim=192, depth=12, heads=3, mlp_dim=768, dim_head=64, dropout=0.):
        super().__init__()
        n_patches = seq_len // patch_size
        self.to_patch_embedding = nn.Conv1d(num_leads, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embedding = nn.Parameter(torch.zeros(1, n_patches, dim))
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                PreNorm(dim, Attention(dim, heads, dim_head, dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout)),
            ])
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):                       # (B, leads, T)
        x = self.to_patch_embedding(x)          # (B, dim, n_patches)
        x = x.transpose(1, 2) + self.pos_embedding  # (B, n_patches, dim)
        for attn, ff in self.blocks:
            x = attn(x) + x
            x = ff(x) + x
        x = self.norm(x)
        return x.mean(dim=1)                    # (B, dim)


def _load_merl(checkpoint_path: Path) -> MERLViTEncoder:
    """Map checkpoint keys (block{n}.{attn|ff}.{norm|fn}.*) to model keys (blocks.{n}.{0|1}.*)."""
    import re
    state  = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model  = MERLViTEncoder()
    own    = model.state_dict()
    mapped = {}

    # Build reverse map: checkpoint_key → model_key
    # Checkpoint: block0.attn.norm.weight  → model: blocks.0.0.norm.weight
    # Checkpoint: block0.attn.fn.*         → model: blocks.0.0.fn.*
    # Checkpoint: block0.ff.norm.weight    → model: blocks.0.1.norm.weight
    # Checkpoint: block0.ff.fn.*           → model: blocks.0.1.fn.*
    for src_key, val in state.items():
        m = re.match(r'^block(\d+)\.(attn|ff)\.(.+)$', src_key)
        if m:
            n, kind, rest = m.group(1), m.group(2), m.group(3)
            idx = "0" if kind == "attn" else "1"
            dst_key = f"blocks.{n}.{idx}.{rest}"
        else:
            dst_key = src_key  # pos_embedding, to_patch_embedding.*, norm.*
        if dst_key in own:
            mapped[dst_key] = val

    missing = [k for k in own if k not in mapped]
    model.load_state_dict(mapped, strict=False)
    print(f"  [MERL] Loaded {len(mapped)}/{len(own)} keys  missing={len(missing)}")
    return model


# ── Extraction pipeline ───────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",     default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache", default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--checkpoint",   default="ecg-signal-modeling/models/merl/checkpoints/MERL_ckpt/vit_tiny_best_encoder.pth")
    p.add_argument("--out",          default="ecg-signal-modeling/outputs/features/merl_vit_ukb_signal_tasks.npz")
    p.add_argument("--batch-size",   type=int, default=128)
    p.add_argument("--limit",        type=int, default=0)
    p.add_argument("--device",       default="auto")
    p.add_argument("--dtype",        choices=["float16","float32"], default="float16")
    return p.parse_args()


def preprocess_merl(sig: np.ndarray, target_len: int = 5000) -> np.ndarray:
    sig = resample(sig.astype(np.float32), target_len, axis=1)
    mu  = sig.mean(axis=1, keepdims=True)
    sd  = sig.std(axis=1, keepdims=True) + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


def main():
    args   = parse_args()
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)

    print("Loading MERL ViT-Tiny encoder ...", flush=True)
    model = _load_merl(ROOT / args.checkpoint)
    model.eval().to(device)
    print(f"  {sum(p.numel() for p in model.parameters())/1e6:.1f}M params  device={device}", flush=True)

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
    for start in tqdm(range(0, len(manifest), args.batch_size), desc="MERL"):
        batch = manifest.iloc[start: start + args.batch_size]
        xs = [preprocess_merl(signals[int(r["_cache_idx"])].astype(np.float32))
              for _, r in batch.iterrows()]
        x = torch.from_numpy(np.stack(xs)).to(device)
        with torch.no_grad():
            feat = model(x).cpu().numpy()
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
        {"model": "merl_vit", "n": int(feat_arr.shape[0]),
         "feat_dim": int(feat_arr.shape[1]), "dtype": str(feat_arr.dtype)}, indent=2))
    print(f"Saved {feat_arr.shape} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
