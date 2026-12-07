#!/usr/bin/env python3
"""Extract frozen PULSE CLS embeddings for CODE-15% ECG images."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor


ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "external_data"
sys.path.insert(0, str(ROOT))

from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, ECGPulseEncoder  # noqa: E402


PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor: CLIPImageProcessor) -> None:
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["image_abs"]).convert("RGB")
        pixel = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel, idx


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_images(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    def resolve(p: str) -> str:
        pp = Path(str(p))
        if pp.is_absolute():
            return str(pp)
        return str((ROOT / pp).resolve())

    out["image_abs"] = out["image"].map(resolve)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CODE-15% PULSE CLS image embeddings.")
    parser.add_argument("--manifest", type=Path, default=EXT / "code15_images_lowq_5y_mortality" / "manifest.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "modeling" / "outputs" / "features" / "code15_pulse_cls_lowq_5y_mortality")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pulse-path", type=Path, default=PULSE_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.manifest, low_memory=False)
    df = resolve_images(df)
    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()
    missing = ~df["image_abs"].map(lambda x: Path(x).exists())
    if missing.any():
        raise FileNotFoundError(f"Missing images: {int(missing.sum())}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[code15-cls] rows={len(df)} exams={df['exam_id'].nunique()} patients={df['patient_id'].nunique()} out={args.out_dir}")
    print(f"[code15-cls] splits={df['split'].value_counts().to_dict()}")
    if args.dry_run:
        return

    device = get_device(args.device)
    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)
    ds = ImageDataset(df, processor)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    encoder = ECGPulseEncoder(args.pulse_path, proj_dim=512, freeze_vit=True).to(device)
    encoder.eval()

    np_dtype = np.float16 if args.dtype == "float16" else np.float32
    cls_mm = np.lib.format.open_memmap(args.out_dir / "cls.npy", mode="w+", dtype=np_dtype, shape=(len(df), 1024))
    with torch.no_grad():
        for pixels, idx in tqdm(loader, desc="extract-code15-cls"):
            cls, _ = encoder.encode_raw(pixels.to(device, non_blocking=True))
            cls_mm[idx.numpy()] = cls.cpu().numpy().astype(np_dtype)
    cls_mm.flush()
    df.to_csv(args.out_dir / "metadata.csv", index=False)
    (args.out_dir / "summary.json").write_text(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "rows": int(len(df)),
                "exams": int(df["exam_id"].nunique()),
                "patients": int(df["patient_id"].nunique()),
                "dtype": args.dtype,
                "cls_shape": [int(len(df)), 1024],
                "splits": df["split"].value_counts().to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[code15-cls] saved {args.out_dir}")


if __name__ == "__main__":
    main()
