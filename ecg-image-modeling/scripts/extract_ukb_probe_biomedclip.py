#!/usr/bin/env python3
"""Extract frozen BiomedCLIP image-tower embeddings for the UKB image
linear-probe cohort.

BiomedCLIP (microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) is a
ViT-B/16 CLIP trained on PubMed figure-caption pairs -- a medical-domain
counterpart to raw_clip in this same benchmark, but not ECG-specific. Weights
are pulled on first run via open_clip's `hf-hub:` loader (~800MB).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
HF_HUB_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, preprocess) -> None:
        self.df = df.reset_index(drop=True)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["image"]).convert("RGB")
        return self.preprocess(img), idx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path,
                    default=ROOT / "ecg-image-modeling" / "outputs" / "manifests" / "ukb_image_probe_cohort.csv")
    p.add_argument("--out", type=Path,
                    default=ROOT / "ecg-signal-modeling" / "outputs" / "features" / "biomedclip_ukb_image_probe.npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    df = pd.read_csv(args.manifest, low_memory=False)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    missing = ~df["image"].map(lambda x: Path(x).exists())
    if missing.any():
        raise FileNotFoundError(f"{int(missing.sum())} images missing on disk")
    print(f"[biomedclip] rows={len(df)}")

    model, _, preprocess = open_clip.create_model_and_transforms(HF_HUB_ID)
    model = model.to(args.device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    ds = ImageDataset(df, preprocess)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=args.device == "cuda")

    with torch.no_grad():
        probe_pixels, _ = ds[0]
        embed_dim = model.encode_image(probe_pixels.unsqueeze(0).to(args.device)).shape[-1]
    print(f"[biomedclip] embed_dim={embed_dim}")

    feats = np.zeros((len(df), embed_dim), dtype=np.float16)
    with torch.no_grad():
        for pixels, idx in tqdm(loader, desc="extract-biomedclip"):
            emb = model.encode_image(pixels.to(args.device, non_blocking=True))
            feats[idx.numpy()] = emb.cpu().numpy().astype(np.float16)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, features=feats, eids=df["eid"].to_numpy(dtype=np.int64))
    print(f"[saved] {args.out}  shape={feats.shape}")


if __name__ == "__main__":
    main()
