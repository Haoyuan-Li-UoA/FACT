#!/usr/bin/env python3
"""Create a degraded 'hard' twin of each training image to close the
rendered(UKB)-vs-real(Chengdu) rendering/layout/compression gap.

Only ever applied to TRAIN images with existing UKB labels -- val, test, and
Chengdu are never touched, so this cannot leak any external-cohort
information into the model; it only makes the labeled UKB training
distribution visually broader (blur, paper fade, creases, camera shadow,
photocopy contrast, scan streaks, rotation, heavier JPEG compression),
closing part of the "clean synthetic render vs. real deployment image"
gap purely through augmentation of data we already have full labels for.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path("__FACT_ROOT__/pipeline")))
from step3_ecg_image_gen import _apply_augmentation, _atomic_save_image  # noqa: E402

OUT_DIR = Path("__FACT_ROOT__/external_data/ecg_images")


def hard_degrade(img_arr: np.ndarray, rng: random.Random) -> np.ndarray:
    return _apply_augmentation(
        img_arr,
        noise_std=rng.uniform(4, 14),
        rotate_deg=rng.uniform(-3.5, 3.5),
        warm=rng.random() < 0.4,
        blur_radius=rng.uniform(0.4, 1.4),
        paper_fade=rng.uniform(0.08, 0.22),
        scan_streaks=rng.uniform(0.0, 8.0) if rng.random() < 0.5 else 0.0,
        creases=rng.random() < 0.35,
        camera_shadow=rng.random() < 0.35,
        photocopy_gray=rng.random() < 0.25,
        strong_yellow=rng.random() < 0.15,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="Manifest from build_small_ihd_prevalent_manifest.py --stage assemble")
    ap.add_argument("--out-manifest", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260718)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    df = pd.read_csv(args.manifest)
    train = df[df.split == "train"].copy()
    kept = df[df.split != "train"].copy()

    new_rows = []
    for _, r in train.iterrows():
        src = Path(r["image"])
        if not src.exists():
            continue
        dst = OUT_DIR / f"{src.stem}_harddeg.jpg"
        if not dst.exists():
            img_arr = np.array(Image.open(src).convert("RGB"))
            degraded = hard_degrade(img_arr, rng)
            _atomic_save_image(Image.fromarray(degraded), dst, "jpg", 62)
        new_rows.append({**r.to_dict(), "image": str(dst), "augmented": True})

    train["augmented"] = False
    kept["augmented"] = False
    out = pd.concat([train, pd.DataFrame(new_rows), kept], ignore_index=True)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_manifest, index=False)
    print(f"wrote {args.out_manifest}: {len(out)} rows ({len(new_rows)} new degraded train twins)")
    print(out.groupby(["split", "augmented"]).size())


if __name__ == "__main__":
    main()
