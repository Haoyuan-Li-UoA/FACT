#!/usr/bin/env python3
"""Extract frozen ECG-FM embeddings for UKB signal tasks (no fairseq_signals needed).

ECG-FM: wav2vec 2.0 pretrained on MIMIC-IV-ECG (physionet split).
  - Feature extractor: 4× Conv1d(256, stride=2) → total stride 16
  - Post-projection: Linear(256→768)
  - Encoder: 12-layer Transformer, dim=768
  - Input: (B, 12, T)  T = 2500 (5s × 500Hz, as in training data)
  - Output: (B, T//16, 768) → mean pool → (B, 768)
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]


# ── Minimal wav2vec2-style model for ECG-FM ──────────────────────────────────

class ConvLayer(nn.Module):
    """Single conv layer: Conv1d + optional GroupNorm + GELU."""
    def __init__(self, in_ch, out_ch, kernel, stride, group_norm=False):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, bias=False)
        self.norm = nn.GroupNorm(out_ch, out_ch) if group_norm else None
        self.act  = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        return self.act(x)


class FeatureExtractor(nn.Module):
    """4× Conv(256, k=2, s=2) as in conv_feature_layers='[(256,2,2)]*4'."""
    def __init__(self, in_d=12):
        super().__init__()
        self.layers = nn.ModuleList([
            ConvLayer(in_d,  256, kernel=2, stride=2, group_norm=True),
            ConvLayer(256,   256, kernel=2, stride=2),
            ConvLayer(256,   256, kernel=2, stride=2),
            ConvLayer(256,   256, kernel=2, stride=2),
        ])

    def forward(self, x):           # (B, in_d, T)
        for layer in self.layers:
            x = layer(x)
        return x                    # (B, 256, T//16)


class PositionalConv(nn.Module):
    """Weight-normalised positional Conv1d (fairseq-style, dim=2 normalization)."""
    def __init__(self, embed_dim=768, kernel=128, groups=16):
        super().__init__()
        self.kernel  = kernel
        self.padding = kernel // 2
        self.groups  = groups
        # Weight-norm stores weight_g and weight_v; we reconstruct weight at load time
        self.conv = nn.Conv1d(embed_dim, embed_dim,
                              kernel_size=kernel, padding=self.padding, groups=groups)
        self.act  = nn.GELU()

    def forward(self, x):               # (B, T, D)
        x = x.transpose(1, 2)          # (B, D, T)
        x = self.conv(x)
        x = x[:, :, : -1]              # remove extra padding token (causal trim)
        x = x.transpose(1, 2)          # (B, T, D)
        return self.act(x)


class TransformerLayer(nn.Module):
    def __init__(self, dim=768, ffn_dim=3072, n_heads=12, dropout=0.1):
        super().__init__()
        self.attn   = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1  = nn.LayerNorm(dim)
        self.norm2  = nn.LayerNorm(dim)
        self.fc1    = nn.Linear(dim, ffn_dim)
        self.fc2    = nn.Linear(ffn_dim, dim)
        self.drop   = nn.Dropout(dropout)
        self.act    = nn.GELU()

    def forward(self, x):
        r, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.drop(r))
        r = self.fc2(self.drop(self.act(self.fc1(x))))
        x = self.norm2(x + self.drop(r))
        return x


class ECGFMEncoder(nn.Module):
    """Inference-only ECG-FM encoder (no masking, no quantizer)."""
    def __init__(self, in_d=12, embed_dim=768, n_layers=12, n_heads=12,
                 ffn_dim=3072, dropout=0.1, pos_conv_k=128, pos_conv_g=16):
        super().__init__()
        self.feature_extractor   = FeatureExtractor(in_d)
        self.layer_norm          = nn.LayerNorm(256)        # post-extractor LN
        self.post_extract_proj   = nn.Linear(256, embed_dim)
        self.dropout_input       = nn.Dropout(dropout)
        self.pos_conv            = PositionalConv(embed_dim, pos_conv_k, pos_conv_g)
        self.encoder_layers      = nn.ModuleList([
            TransformerLayer(embed_dim, ffn_dim, n_heads, dropout)
            for _ in range(n_layers)
        ])
        self.encoder_layer_norm  = nn.LayerNorm(embed_dim)

    def forward(self, x):               # (B, in_d, T)
        x = self.feature_extractor(x)  # (B, 256, T//16)
        x = x.transpose(1, 2)          # (B, T//16, 256)
        x = self.layer_norm(x)
        x = self.post_extract_proj(x)  # (B, T//16, 768)
        x = self.dropout_input(x)
        x = x + self.pos_conv(x)       # positional encoding
        for layer in self.encoder_layers:
            x = layer(x)
        x = self.encoder_layer_norm(x)
        return x.mean(dim=1)            # (B, 768)


def _load_ecgfm(checkpoint_path: Path) -> ECGFMEncoder:
    """Load ECG-FM weights from fairseq checkpoint into our ECGFMEncoder."""
    ck     = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state  = ck["model"]
    model  = ECGFMEncoder()
    own    = model.state_dict()
    mapped = {}

    for dst_key in own:
        # Feature extractor: feature_extractor.conv_layers.N.M.* → feature_extractor.layers.N.{conv,norm,act}
        if dst_key.startswith("feature_extractor.layers."):
            parts = dst_key.split(".")  # ['feature_extractor','layers',N,'conv'/'norm',...]
            n = int(parts[2])
            sub_kind = parts[3]         # 'conv' or 'norm'
            param    = ".".join(parts[4:])
            if sub_kind == "conv":
                src_key = f"feature_extractor.conv_layers.{n}.0.{param}"
            elif sub_kind == "norm":
                # group norm stored as conv_layers.0.2.weight / bias
                src_key = f"feature_extractor.conv_layers.{n}.2.{param}"
            else:
                continue
            if src_key in state:
                mapped[dst_key] = state[src_key]

        elif dst_key == "layer_norm.weight":
            mapped[dst_key] = state.get("layer_norm.weight")
        elif dst_key == "layer_norm.bias":
            mapped[dst_key] = state.get("layer_norm.bias")

        elif dst_key.startswith("post_extract_proj."):
            mapped[dst_key] = state.get(dst_key)

        elif dst_key.startswith("pos_conv.conv."):
            # Weight-norm: reconstruct weight = weight_v / ||weight_v||_dim2 * weight_g
            wv = state.get("conv_pos.pos_conv.0.weight_v")
            wg = state.get("conv_pos.pos_conv.0.weight_g")
            if wv is not None and wg is not None and dst_key == "pos_conv.conv.weight":
                # dim=2 normalization: norm over kernel dimension
                norm = wv.norm(dim=2, keepdim=True)
                w    = (wv / (norm + 1e-8)) * wg
                mapped[dst_key] = w
            elif dst_key == "pos_conv.conv.bias":
                mapped[dst_key] = state.get("conv_pos.pos_conv.0.bias")

        elif dst_key.startswith("encoder_layers."):
            # encoder_layers.N.{attn,norm1,norm2,fc1,fc2}
            parts    = dst_key.split(".")
            n        = int(parts[1])
            sub_kind = parts[2]
            param    = ".".join(parts[3:])
            attn_map = {"in_proj_weight": None, "in_proj_bias": None,
                        "out_proj.weight": "out_proj.weight", "out_proj.bias": "out_proj.bias"}
            sub_map  = {
                "attn":  f"encoder.layers.{n}.self_attn",
                "norm1": f"encoder.layers.{n}.self_attn_layer_norm",
                "norm2": f"encoder.layers.{n}.final_layer_norm",
                "fc1":   f"encoder.layers.{n}.fc1",
                "fc2":   f"encoder.layers.{n}.fc2",
            }
            if sub_kind in sub_map:
                src_pre = sub_map[sub_kind]
                src_key = f"{src_pre}.{param}"
                if src_key in state:
                    mapped[dst_key] = state[src_key]
                # MultiheadAttention in_proj: combine k,q,v
                elif sub_kind == "attn" and param == "in_proj_weight":
                    q = state.get(f"{src_pre}.q_proj.weight")
                    k = state.get(f"{src_pre}.k_proj.weight")
                    v = state.get(f"{src_pre}.v_proj.weight")
                    if q is not None:
                        mapped[dst_key] = torch.cat([q, k, v], dim=0)
                elif sub_kind == "attn" and param == "in_proj_bias":
                    q = state.get(f"{src_pre}.q_proj.bias")
                    k = state.get(f"{src_pre}.k_proj.bias")
                    v = state.get(f"{src_pre}.v_proj.bias")
                    if q is not None:
                        mapped[dst_key] = torch.cat([q, k, v], dim=0)

        elif dst_key.startswith("encoder_layer_norm."):
            src_key = dst_key.replace("encoder_layer_norm.", "encoder.layer_norm.")
            mapped[dst_key] = state.get(src_key)

    missing = [k for k in own if k not in mapped or mapped[k] is None]
    loaded  = {k: v for k, v in mapped.items() if v is not None}
    model.load_state_dict(loaded, strict=False)
    if missing:
        print(f"  [ECG-FM] {len(missing)} missing keys: {missing[:5]}")
    print(f"  [ECG-FM] Loaded {len(loaded)}/{len(own)} keys")
    return model


# ── Extraction pipeline ───────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",     default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache", default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--checkpoint",   default="ecg-signal-modeling/models/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt")
    p.add_argument("--out",          default="ecg-signal-modeling/outputs/features/ecgfm_ukb_signal_tasks.npz")
    p.add_argument("--batch-size",   type=int, default=64)
    p.add_argument("--target-len",   type=int, default=2500,
                   help="Temporal length of input signal (samples). 2500=5s@500Hz")
    p.add_argument("--limit",        type=int, default=0)
    p.add_argument("--device",       default="auto")
    p.add_argument("--dtype",        choices=["float16","float32"], default="float16")
    return p.parse_args()


def preprocess_ecgfm(sig: np.ndarray, target_len: int = 2500) -> np.ndarray:
    """sig: (12, L) → (12, target_len), z-score per lead."""
    sig = resample(sig.astype(np.float32), target_len, axis=1)
    mu  = sig.mean(axis=1, keepdims=True)
    sd  = sig.std(axis=1, keepdims=True) + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


def main():
    args   = parse_args()
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)

    print("Loading ECG-FM ...", flush=True)
    model = _load_ecgfm(ROOT / args.checkpoint)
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
    for start in tqdm(range(0, len(manifest), args.batch_size), desc="ECG-FM"):
        batch = manifest.iloc[start: start + args.batch_size]
        xs = [preprocess_ecgfm(signals[int(r["_cache_idx"])].astype(np.float32), args.target_len)
              for _, r in batch.iterrows()]
        x = torch.from_numpy(np.stack(xs)).to(device)   # (B, 12, 2500)
        with torch.no_grad():
            feat = model(x).cpu().numpy()                # (B, 768)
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
        {"model": "ecgfm", "n": int(feat_arr.shape[0]),
         "feat_dim": int(feat_arr.shape[1]), "dtype": str(feat_arr.dtype)}, indent=2))
    print(f"Saved {feat_arr.shape} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
