#!/usr/bin/env python3
"""Extract frozen CLS embeddings for the UKB image linear-probe cohort.

Supports two CLIP-ViT-L/14-336 variants sharing the same architecture and
image preprocessing, so they are directly comparable in the linear probe:

  --variant raw_clip  vanilla openai/clip-vit-large-patch14-336 (no ECG tuning)
  --variant pulse      PULSE-7B's vision tower (same base ViT, ECG-instruction
                        fine-tuned) -- isolates what ECG-specific tuning added
                        on top of generic web-image CLIP pretraining.

Output .npz matches the signal-side probe format: {"features": (N, 1024),
"eids": (N,)}, directly loadable by a probe_image_models.py analogous to
ecg-signal-modeling/scripts/probe_all_models.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ecg-image-modeling"))

from ecdd.pulse_encoder import CLIP_VIT_ID, load_pulse_vision_tower  # noqa: E402

PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor: CLIPImageProcessor) -> None:
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["image"]).convert("RGB")
        pixel = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel, idx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["raw_clip", "pulse"], required=True)
    p.add_argument("--manifest", type=Path,
                    default=ROOT / "ecg-image-modeling" / "outputs" / "manifests" / "ukb_image_probe_cohort.csv")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    out = args.out or (ROOT / "ecg-signal-modeling" / "outputs" / "features" / f"{args.variant}_ukb_image_probe.npz")

    df = pd.read_csv(args.manifest, low_memory=False)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    missing = ~df["image"].map(lambda x: Path(x).exists())
    if missing.any():
        raise FileNotFoundError(f"{int(missing.sum())} images missing on disk")
    print(f"[{args.variant}] rows={len(df)}")

    device = torch.device(args.device)
    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)
    if args.variant == "raw_clip":
        vit = CLIPVisionModel.from_pretrained(CLIP_VIT_ID)
    else:
        vit = load_pulse_vision_tower(PULSE_PATH)
    vit = vit.to(device).eval()
    for param in vit.parameters():
        param.requires_grad_(False)

    ds = ImageDataset(df, processor)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=device.type == "cuda")

    feats = np.zeros((len(df), 1024), dtype=np.float16)
    with torch.no_grad():
        for pixels, idx in tqdm(loader, desc=f"extract-{args.variant}"):
            hidden = vit(pixel_values=pixels.to(device, non_blocking=True)).last_hidden_state
            cls = hidden[:, 0, :]
            feats[idx.numpy()] = cls.cpu().numpy().astype(np.float16)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, features=feats, eids=df["eid"].to_numpy(dtype=np.int64))
    print(f"[saved] {out}  shape={feats.shape}")


if __name__ == "__main__":
    main()
