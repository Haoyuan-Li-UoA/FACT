#!/usr/bin/env python3
"""Quantify whether patch attention actually concentrates on ECG trace ink,
rather than eyeballing one overlay image.

For each test-set image: compute per-patch "ink density" (fraction of
darker-than-paper pixels in that patch's image region) on the *original*
rendered image, then correlate it against the model's per-patch attention
weight. Compare the resulting correlation distribution (across many eids)
against a null built by shuffling each image's own attention weights across
its own patches -- this controls for the fact that ink is not uniformly
distributed (there is more ink near the center of a strip than in margins),
so a naive "attention overlaps ink" check without a shuffled null would be
biased toward looking like alignment even for a spatially uninformative
attention map.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import pearsonr
from tqdm.auto import tqdm

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ecg-af-prognosis-AAAI-2027" / "scripts"))
from train_ihd_death_morphology_student import build_head  # noqa: E402


def ink_density_grid(image_path: Path, grid: int, bg_color=(252, 236, 233), thresh: float = 40.0) -> np.ndarray:
    """Fraction of "ink" (dark, non-paper) pixels per grid cell, grid x grid."""
    img = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32)
    bg = np.array(bg_color, dtype=np.float32)
    dist = np.sqrt(((img - bg) ** 2).sum(axis=-1))
    ink = (dist > thresh).astype(np.float32)
    h, w = ink.shape
    # pad to a multiple of grid so we can reshape cleanly
    ph = (-h) % grid
    pw = (-w) % grid
    if ph or pw:
        ink = np.pad(ink, ((0, ph), (0, pw)))
    h2, w2 = ink.shape
    cell_h, cell_w = h2 // grid, w2 // grid
    density = ink.reshape(grid, cell_h, grid, cell_w).mean(axis=(1, 3))
    return density  # (grid, grid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path,
                         default=ROOT / "ecg-image-modeling/outputs/features/ihd_death_full")
    parser.add_argument("--n-shuffle", type=int, default=200)
    parser.add_argument("--out", type=Path,
                         default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/attention_ink_alignment.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = argparse.Namespace(**ckpt["args"])
    model = build_head(ckpt_args, n_morph=len(ckpt["morph_targets"])).to(device)
    model.load_state_dict(ckpt["patch_head"])
    model.eval()

    meta = pd.read_csv(args.feature_dir / "metadata.csv").reset_index().rename(columns={"index": "row_idx"})
    test = meta[meta["split"] == "test"].reset_index(drop=True)
    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")

    rng = np.random.default_rng(args.seed)
    rows = []
    for _, r in tqdm(test.iterrows(), total=len(test), desc="alignment"):
        idx = int(r["row_idx"])
        img_path = Path(r["image"])
        if not img_path.is_absolute():
            img_path = ROOT / img_path
        if not img_path.exists():
            continue
        cls_t = torch.as_tensor(np.array(cls_arr[idx:idx + 1]), dtype=torch.float32, device=device)
        patch_t = torch.as_tensor(np.array(patches_arr[idx:idx + 1]), dtype=torch.float32, device=device)
        with torch.no_grad():
            attn = model.attention_map(cls_t, patch_t)[0].cpu().numpy()
        grid = attn.shape[0]
        density = ink_density_grid(img_path, grid)

        a_flat = attn.flatten()
        d_flat = density.flatten()
        if a_flat.std() == 0 or d_flat.std() == 0:
            continue
        real_r, _ = pearsonr(a_flat, d_flat)

        null_rs = []
        for _ in range(args.n_shuffle):
            perm = rng.permutation(a_flat)
            nr, _ = pearsonr(perm, d_flat)
            null_rs.append(nr)
        null_rs = np.array(null_rs)

        rows.append({
            "eid": int(r["eid"]),
            "style": int(r["style"]),
            "image": str(r["image"]),
            "attn_ink_corr": real_r,
            "null_mean": null_rs.mean(),
            "null_std": null_rs.std(),
            "percentile_vs_null": float((null_rs < real_r).mean()),
        })

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"n images analyzed: {len(out)}")
    print(f"mean attn-ink correlation: {out['attn_ink_corr'].mean():.4f}")
    print(f"mean null correlation:     {out['null_mean'].mean():.4f}")
    print(f"fraction of images where real corr > 95th pct of null: "
          f"{(out['percentile_vs_null'] > 0.95).mean():.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
