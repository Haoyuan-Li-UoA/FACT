#!/usr/bin/env python3
"""Extract frozen Qwen2.5-VL-3B vision-tower embeddings for the UKB image
linear-probe cohort.

Qwen2.5-VL uses a dynamic-resolution ViT (no fixed CLS token): each image is
patchified into a variable number of merged tokens depending on resolution.
We run the vision tower alone (never the 3B language model / generate loop)
and mean-pool the token sequence per image to get one fixed-size (2048-d)
embedding, directly comparable to the CLS embeddings from the CLIP-family
models in this same probe cohort.

Images are processed one at a time because Qwen2.5-VL packs all images in a
batch into one flat token sequence described by `image_grid_thw`; per-image
batching keeps the pooling unambiguous at the cost of some throughput.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # avoid tripping the broken TF install shared via --system-site-packages

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[2]
QWEN_PATH = Path("__FACT_ROOT__/external_data/model_cache/Qwen2.5-VL-3B-Instruct")
EMBED_DIM = 2048


def resolve_snapshot(path: Path) -> Path:
    snaps = list((path / "snapshots").iterdir())
    return snaps[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path,
                    default=ROOT / "ecg-image-modeling" / "outputs" / "manifests" / "ukb_image_probe_cohort.csv")
    p.add_argument("--out", type=Path,
                    default=ROOT / "ecg-signal-modeling" / "outputs" / "features" / "qwen25vl_ukb_image_probe.npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    df = pd.read_csv(args.manifest, low_memory=False)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    missing = ~df["image"].map(lambda x: Path(x).exists())
    if missing.any():
        raise FileNotFoundError(f"{int(missing.sum())} images missing on disk")
    print(f"[qwen25vl] rows={len(df)}")

    model_path = resolve_snapshot(QWEN_PATH)
    processor = AutoProcessor.from_pretrained(
        model_path, local_files_only=True, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(args.device).eval()
    visual = model.visual
    for param in visual.parameters():
        param.requires_grad_(False)

    feats = np.zeros((len(df), EMBED_DIM), dtype=np.float16)
    with torch.no_grad():
        for i, row in tqdm(df.iterrows(), total=len(df), desc="extract-qwen25vl"):
            img = Image.open(row["image"]).convert("RGB")
            inputs = processor.image_processor(images=img, return_tensors="pt")
            grid_thw = inputs["image_grid_thw"].to(args.device)
            pixel_values = inputs["pixel_values"].to(args.device, dtype=model.dtype)
            tokens = visual(pixel_values, grid_thw=grid_thw)  # (n_merged_tokens, 2048)
            pooled = tokens.float().mean(dim=0)
            feats[i] = pooled.cpu().numpy().astype(np.float16)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, features=feats, eids=df["eid"].to_numpy(dtype=np.int64))
    print(f"[saved] {args.out}  shape={feats.shape}")


if __name__ == "__main__":
    main()
