#!/usr/bin/env python3
"""Cache PULSE CLS + patch embeddings for ECG images.

The cache lets us train stronger ECG heads over the full 14x14 patch grid
without repeatedly running the heavy PULSE/CLIP vision tower.
"""
from __future__ import annotations

import argparse
import json
import math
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
sys.path.insert(0, str(ROOT))

from modeling.ecdd.config import load_config, resolve_path  # noqa: E402
from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, ECGPulseEncoder  # noqa: E402


PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


class ECGImageOnlyDataset(Dataset):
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


def get_device(name: str) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def finite_bins(raw: list) -> list[float]:
    out = [float("inf") if str(x).lower() in {"inf", "infinity"} else float(x) for x in raw]
    if not math.isinf(out[-1]):
        out.append(float("inf"))
    return out


def load_embedding_manifest(
    cfg: dict,
    project_root: Path,
    diseases: list[str],
    manifest_path: Path | None = None,
) -> pd.DataFrame:
    if manifest_path is None:
        manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "ecg_image_manifest_balanced.csv"
    else:
        manifest_path = manifest_path if manifest_path.is_absolute() else project_root / manifest_path
    df = pd.read_csv(manifest_path, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce")

    def resolve_image(p: str) -> str:
        pp = Path(p)
        return str(pp) if pp.is_absolute() else str(project_root / pp)

    df["image"] = df["image"].map(resolve_image)

    clinical_manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "clinical_ecg_matched_manifest.csv"
    years_cols = [f"years_to_{d}" for d in diseases]
    missing_years = [c for c in years_cols if c not in df.columns]
    merge_cols = ["eid"] + missing_years
    if "split" not in df.columns:
        merge_cols.append("split")
    if len(merge_cols) > 1:
        clin = pd.read_csv(clinical_manifest_path, usecols=merge_cols, low_memory=False)
        clin["eid"] = pd.to_numeric(clin["eid"], errors="coerce")
        df = df.merge(clin, on="eid", how="left")
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract full PULSE patch embeddings for ECG images.")
    parser.add_argument("--config", default="modeling/configs/lowq_residual_fusion.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-tag", default="pulse_patch_lowq")
    parser.add_argument("--manifest-path", default=None, help="Optional ECG image manifest CSV. Defaults to balanced low-quality manifest.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--limit", type=int, default=0, help="Optional first-N rows for smoke tests.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    diseases = list(cfg["task"]["diseases"])
    ecg_cfg = cfg.get("ecg_model", {})
    pulse_path = Path(ecg_cfg.get("pulse_path", str(PULSE_PATH)))
    out_dir = resolve_path(project_root, cfg["outputs"].get("feature_dir", "modeling/outputs/features")) / args.feature_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_embedding_manifest(cfg, project_root, diseases, Path(args.manifest_path) if args.manifest_path else None)
    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    print(f"[pulse-embed] rows={len(df)} eids={df.eid.nunique()} out={out_dir}")
    print(f"[pulse-embed] splits={df['split'].value_counts().to_dict()}")
    if args.dry_run:
        return

    device = get_device(args.device)
    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)
    ds = ECGImageOnlyDataset(df, processor)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    encoder = ECGPulseEncoder(pulse_path, proj_dim=int(ecg_cfg.get("proj_dim", 512)), freeze_vit=True).to(device)
    encoder.eval()

    np_dtype = np.float16 if args.dtype == "float16" else np.float32
    cls_mm = None
    patch_mm = None
    patch_count = None
    patch_dim = None

    with torch.no_grad():
        for pixels, idx in tqdm(loader, desc="extract-pulse-patches"):
            pixels = pixels.to(device, non_blocking=True)
            cls, patches = encoder.encode_raw(pixels)
            if cls_mm is None:
                patch_count = int(patches.shape[1])
                patch_dim = int(patches.shape[2])
                side = int(patch_count ** 0.5)
                if side * side != patch_count:
                    raise RuntimeError(f"PULSE patch count is not a square grid: {patch_count}")
                print(f"[pulse-embed] detected patch grid: {side}x{side}={patch_count}, dim={patch_dim}")
                cls_mm = np.lib.format.open_memmap(out_dir / "cls.npy", mode="w+", dtype=np_dtype, shape=(len(df), int(cls.shape[1])))
                patch_mm = np.lib.format.open_memmap(
                    out_dir / "patches.npy",
                    mode="w+",
                    dtype=np_dtype,
                    shape=(len(df), patch_count, patch_dim),
                )
            rows = idx.numpy()
            cls_mm[rows] = cls.cpu().numpy().astype(np_dtype)
            patch_mm[rows] = patches.cpu().numpy().astype(np_dtype)

    cls_mm.flush()
    patch_mm.flush()
    df.to_csv(out_dir / "metadata.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "feature_tag": args.feature_tag,
                "n_rows": int(len(df)),
                "n_eids": int(df.eid.nunique()),
                "dtype": args.dtype,
                "cls_shape": [int(len(df)), 1024],
                "patches_shape": [int(len(df)), int(patch_count), int(patch_dim)],
                "patch_grid": [int(int(patch_count ** 0.5)), int(int(patch_count ** 0.5))],
                "diseases": diseases,
                "onset_bins": finite_bins(ecg_cfg.get("onset_bins", cfg["clinical_model"].get("onset_bins", [0, 1, 3, 5, 10, "inf"]))),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[pulse-embed] saved {out_dir}")


if __name__ == "__main__":
    main()
