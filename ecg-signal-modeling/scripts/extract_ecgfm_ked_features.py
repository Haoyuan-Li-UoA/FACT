#!/usr/bin/env python3
"""Extract frozen ECGFM-KED xresnet1d101 backbone embeddings for UKB signal tasks.

ECGFM-KED (Knowledge-Enhanced ECG Foundation, Wan 2024):
  - Input : (B, 12, L) — 12-lead, 500Hz × 10s = 5000 samples
  - Backbone: xresnet1d101 (expansion=4, layers=[3,4,23,3], kernel_size=5)
  - Output: (B, 768, T') → global avg pool → (B, 768)
  - Checkpoint key: "ecg_model"

Output: ecgfm_ked_ukb_signal_tasks.npz [eids, manifest_index, features(N,768)]
"""
from __future__ import annotations

import argparse
import enum
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import resample
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Standalone XResNet1d backbone (no fastai dependency)
# Based on: https://github.com/control-spiderman/ECGFM-KED
# ---------------------------------------------------------------------------

def _delegates(to=None, keep=False):
    def _f(f):
        if to is None:
            to_f, from_f = f.__base__.__init__, f.__init__
        else:
            to_f, from_f = to, f
        sig = inspect.signature(from_f)
        sigd = dict(sig.parameters)
        k = sigd.pop("kwargs")
        s2 = {k: v for k, v in inspect.signature(to_f).parameters.items()
              if v.default != inspect.Parameter.empty and k not in sigd}
        sigd.update(s2)
        if keep:
            sigd["kwargs"] = k
        from_f.__signature__ = sig.replace(parameters=sigd.values())
        return f
    return _f


def _store_attr(self, nms):
    mod = inspect.currentframe().f_back.f_locals
    for n in re.split(", *", nms):
        setattr(self, n, mod[n])


_NormType = enum.Enum("NormType", "Batch BatchZero Weight Spectral Instance InstanceZero")


def _init_default(m, func=nn.init.kaiming_normal_):
    if func and hasattr(m, "weight"):
        func(m.weight)
    with torch.no_grad():
        if getattr(m, "bias", None) is not None:
            m.bias.fill_(0.0)
    return m


def _get_norm(prefix, nf, ndim=2, zero=False, **kwargs):
    assert 1 <= ndim <= 3
    bn = getattr(nn, f"{prefix}{ndim}d")(nf, **kwargs)
    if bn.affine:
        bn.bias.data.fill_(1e-3)
        bn.weight.data.fill_(0.0 if zero else 1.0)
    return bn


def _BatchNorm(nf, ndim=2, norm_type=_NormType.Batch, **kwargs):
    return _get_norm("BatchNorm", nf, ndim, zero=norm_type == _NormType.BatchZero, **kwargs)


class _ConvLayer(nn.Sequential):
    def __init__(self, ni, nf, ks=3, stride=1, padding=None, bias=None, ndim=2,
                 norm_type=_NormType.Batch, bn_1st=True, act_cls=nn.ReLU,
                 transpose=False, init=nn.init.kaiming_normal_, xtra=None, **kwargs):
        if padding is None:
            padding = (ks - 1) // 2 if not transpose else 0
        bn = norm_type in (_NormType.Batch, _NormType.BatchZero)
        if bias is None:
            bias = not bn
        conv_cls = getattr(nn, f"Conv{'Transpose' if transpose else ''}{ndim}d")
        conv = _init_default(
            conv_cls(ni, nf, kernel_size=ks, bias=bias, stride=stride, padding=padding, **kwargs), init
        )
        layers = [conv]
        act_bn = []
        if act_cls is not None:
            act_bn.append(act_cls())
        if bn:
            act_bn.append(_BatchNorm(nf, norm_type=norm_type, ndim=ndim))
        if bn_1st:
            act_bn.reverse()
        layers += act_bn
        if xtra:
            layers.append(xtra)
        super().__init__(*layers)


def _AvgPool(ks=2, stride=None, padding=0, ndim=2, ceil_mode=False):
    assert 1 <= ndim <= 3
    return getattr(nn, f"AvgPool{ndim}d")(ks, stride=stride, padding=padding, ceil_mode=ceil_mode)


class _ResBlock(nn.Module):
    @_delegates(_ConvLayer.__init__)
    def __init__(self, expansion, ni, nf, stride=1, kernel_size=3, groups=1,
                 reduction=None, nh1=None, nh2=None, dw=False, g2=1, sa=False, sym=False,
                 norm_type=_NormType.Batch, act_cls=nn.ReLU, ndim=2,
                 pool=_AvgPool, pool_first=True, **kwargs):
        super().__init__()
        norm2 = (_NormType.BatchZero if norm_type == _NormType.Batch else norm_type)
        if nh2 is None:
            nh2 = nf
        if nh1 is None:
            nh1 = nh2
        nf, ni = nf * expansion, ni * expansion
        k0 = dict(norm_type=norm_type, act_cls=act_cls, ndim=ndim, **kwargs)
        k1 = dict(norm_type=norm2, act_cls=None, ndim=ndim, **kwargs)
        layers = [
            _ConvLayer(ni, nh1, 1, **k0),
            _ConvLayer(nh1, nh2, kernel_size, stride=stride,
                       groups=nh1 if dw else groups, **k0),
            _ConvLayer(nh2, nf, 1, groups=g2, **k1),
        ]
        self.convs = nn.Sequential(*layers)
        self.convpath = nn.Sequential(self.convs)  # convpath.0 == convs
        idpath = []
        if ni != nf:
            idpath.append(_ConvLayer(ni, nf, 1, act_cls=None, ndim=ndim, **kwargs))
        if stride != 1:
            idpath.insert((1, 0)[pool_first], pool(2, ndim=ndim, ceil_mode=True))
        self.idpath = nn.Sequential(*idpath)
        self.act = nn.ReLU(inplace=True) if act_cls is nn.ReLU else act_cls()

    def forward(self, x):
        return self.act(self.convpath(x) + self.idpath(x))


def _init_cnn(m):
    if getattr(m, "bias", None) is not None:
        nn.init.constant_(m.bias, 0)
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight)
    for layer in m.children():
        _init_cnn(layer)


class XResNet1dBackbone(nn.Sequential):
    """xresnet1d101 backbone WITHOUT classification head — outputs (B, 768, T')."""
    @_delegates(_ResBlock)
    def __init__(self, expansion, layers, input_channels=3, stem_szs=(32, 32, 64),
                 kernel_size=5, kernel_size_stem=5, widen=1.0, act_cls=nn.ReLU, **kwargs):
        _store_attr(self, "expansion,act_cls")
        self.block = _ResBlock
        stem_szs = [input_channels, *stem_szs]
        stem = [
            _ConvLayer(stem_szs[i], stem_szs[i + 1], ks=kernel_size_stem,
                       stride=2 if i == 0 else 1, act_cls=act_cls, ndim=1)
            for i in range(3)
        ]
        block_szs = [int(o * widen) for o in [64, 128, 128, 192] + [32] * (len(layers) - 4)]
        block_szs = [64 // expansion] + block_szs
        blocks = [
            self._make_layer(ni=block_szs[i], nf=block_szs[i + 1], blocks=l,
                             stride=1 if i == 0 else 2, kernel_size=kernel_size,
                             sa=False, ndim=1, **kwargs)
            for i, l in enumerate(layers)
        ]
        super().__init__(*stem, nn.MaxPool1d(kernel_size=3, stride=2, padding=1), *blocks)
        _init_cnn(self)

    def _make_layer(self, ni, nf, blocks, stride, kernel_size, sa, **kwargs):
        return nn.Sequential(*[
            self.block(self.expansion, ni if i == 0 else nf, nf,
                       stride=stride if i == 0 else 1, kernel_size=kernel_size,
                       act_cls=self.act_cls, sa=False, **kwargs)
            for i in range(blocks)
        ])


def xresnet1d101_backbone(input_channels=12, kernel_size=5, **kwargs):
    """Returns xresnet1d101 backbone (no head): (B, C, T) → (B, 768, T')."""
    return XResNet1dBackbone(4, [3, 4, 23, 3],
                             input_channels=input_channels,
                             kernel_size=kernel_size, **kwargs)


# ---------------------------------------------------------------------------
# ECGFM-KED wrapper: backbone + global avg pool → (B, 768)
# ---------------------------------------------------------------------------

class ECGFMKEDEncoder(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        feat = self.backbone(x)   # (B, 768, T')
        feat = self.pool(feat)    # (B, 768, 1)
        return feat.squeeze(-1)   # (B, 768)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",     default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-cache", default="ecg-signal-modeling/outputs/features/ukb_raw_signal_500hz_cache.npz")
    p.add_argument("--checkpoint",   default="ecg-signal-modeling/models/ecgfm_ked/ecgfm_ked_best.pt")
    p.add_argument("--out",          default="ecg-signal-modeling/outputs/features/ecgfm_ked_ukb_signal_tasks.npz")
    p.add_argument("--batch-size",   type=int, default=32)
    p.add_argument("--limit",        type=int, default=0)
    p.add_argument("--device",       default="auto")
    p.add_argument("--dtype",        choices=["float16", "float32"], default="float16")
    return p.parse_args()


def preprocess_ecgfm_ked(sig: np.ndarray, target_len: int = 5000) -> np.ndarray:
    """sig: (12, L) → (12, 5000) resampled + z-score per lead."""
    sig = resample(sig.astype(np.float32), target_len, axis=1)  # (12, 5000)
    mu = sig.mean(axis=1, keepdims=True)
    sd = sig.std(axis=1, keepdims=True) + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


def main():
    args = parse_args()
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)

    print("Building ECGFM-KED xresnet1d101 backbone ...", flush=True)
    backbone = xresnet1d101_backbone(input_channels=12, kernel_size=5)
    encoder = ECGFMKEDEncoder(backbone)

    ckpt_path = ROOT / args.checkpoint
    print(f"Loading checkpoint from {ckpt_path} ...", flush=True)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["ecg_model"]
    missing, unexpected = encoder.backbone.load_state_dict(state_dict, strict=True)
    print(f"  Loaded — missing={len(missing)}, unexpected={len(unexpected)}", flush=True)

    encoder.eval().to(device)
    n_params = sum(p.numel() for p in encoder.parameters()) / 1e6
    print(f"  {n_params:.1f}M params  embed_dim=768  device={device}", flush=True)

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
    for start in tqdm(range(0, len(manifest), args.batch_size), desc="ECGFM-KED"):
        batch = manifest.iloc[start: start + args.batch_size]
        xs = [preprocess_ecgfm_ked(signals[int(r["_cache_idx"])].astype(np.float32))
              for _, r in batch.iterrows()]
        x = torch.from_numpy(np.stack(xs)).to(device)   # (B, 12, 5000)
        with torch.no_grad():
            feat = encoder(x).cpu().numpy()              # (B, 768)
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
        {"model": "ecgfm_ked", "n": int(feat_arr.shape[0]),
         "feat_dim": int(feat_arr.shape[1]), "dtype": str(feat_arr.dtype)}, indent=2))
    print(f"Saved {feat_arr.shape} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
