#!/usr/bin/env python3
"""Stage 2: CLIP-style cross-modal alignment.

Clinical encoder (frozen from MAE) ← InfoNCE → ECG CLIP projection (trainable).

Per the thesis methodology:
  - Clinical encoder is frozen after Stage 1 (MAE pretraining).
  - Only the ECG CLIP projection head (Linear 1024→d_clin + LayerNorm) is trained.
  - L2-normalise both CLS vectors; symmetric InfoNCE with learnable temperature.
  - After convergence, freeze the ECG projection (saved in clip_best.pt).
"""
from __future__ import annotations

import argparse
import csv
import random
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.clinical_setmae import ClinicalPreprocessor, MissingAwareFeatureEncoder
from modeling.ecdd.config import load_config, resolve_path
from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, VISION_DIM, ECGPulseEncoder

PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CLIPPairDataset(Dataset):
    """One ECG image per eid (randomly sampled) + clinical features.

    For training: each call to __getitem__ randomly picks one of the eid's available
    augmentation styles, so the CLIP projection sees all style variants across epochs.
    For validation: pass random_style=False to always pick the canonical image (lowest
    style index), giving deterministic evaluation.
    """

    def __init__(
        self,
        eids: list[int],                       # ordered list of unique eids
        eid_to_images: dict[int, list[str]],   # eid → list of resolved image paths
        clin_values: np.ndarray,               # (N_eids, n_features) float32
        clin_observed: np.ndarray,
        eid_to_clin_idx: dict[int, int],
        processor: CLIPImageProcessor,
        random_style: bool = True,
    ) -> None:
        self.eids = eids
        self.eid_to_images = eid_to_images
        self.clin_values = clin_values
        self.clin_observed = clin_observed
        self.eid_to_clin_idx = eid_to_clin_idx
        self.processor = processor
        self.random_style = random_style

    def __len__(self) -> int:
        return len(self.eids)

    def __getitem__(self, idx: int):
        eid = self.eids[idx]
        images = self.eid_to_images[eid]
        # Training: random style each step → projection robust to augmentation
        # Validation: canonical image (sorted first = lowest style number)
        # Use random.choice (not np.random) so PyTorch worker seeding takes effect
        path = random.choice(images) if self.random_style else images[0]
        img = Image.open(path).convert("RGB")
        pixel = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        cidx = self.eid_to_clin_idx[eid]
        values = torch.as_tensor(self.clin_values[cidx], dtype=torch.float32)
        observed = torch.as_tensor(self.clin_observed[cidx], dtype=torch.float32)
        return pixel, values, observed, eid


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def infonce_loss(z_ecg: torch.Tensor, z_clin: torch.Tensor, log_temp: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE loss (CLIP-style).

    z_ecg, z_clin: (B, d) L2-normalised unit vectors.
    Temperature t = exp(log_temp) scales the similarity matrix.
    """
    t = log_temp.exp()
    S = z_ecg @ z_clin.T * t          # (B, B)
    labels = torch.arange(len(z_ecg), device=z_ecg.device)
    loss_ecg2clin = F.cross_entropy(S, labels)
    loss_clin2ecg = F.cross_entropy(S.T, labels)
    return 0.5 * (loss_ecg2clin + loss_clin2ecg)


def load_frozen_clinical_encoder(
    cfg: dict,
    project_root: Path,
    device: torch.device,
) -> tuple[MissingAwareFeatureEncoder, ClinicalPreprocessor]:
    """Load MAE-pretrained clinical encoder and its preprocessor, then freeze."""
    clin_cfg = cfg["clinical_model"]
    feature_tag = str(clin_cfg["feature_tag"])
    model_dir = resolve_path(project_root, cfg["outputs"]["model_dir"])
    clin_out = model_dir / f"clinical_setmae_multitask_{feature_tag}"

    preprocessor = ClinicalPreprocessor.load(clin_out / "preprocessor.json")
    ckpt_path = clin_out / "multitask_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device)

    encoder = MissingAwareFeatureEncoder(
        n_features=len(preprocessor.feature_columns),
        d_model=int(clin_cfg.get("d_model", 128)),
        n_heads=int(clin_cfg.get("n_heads", 4)),
        n_layers=int(clin_cfg.get("n_layers", 3)),
        dropout=float(clin_cfg.get("dropout", 0.10)),
    ).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()
    print(f"[clip] loaded frozen clinical encoder from {ckpt_path} (n_features={len(preprocessor.feature_columns)})")
    return encoder, preprocessor


def build_eid_images(
    manifest_path: Path,
    split: str,
    project_root: Path,
) -> tuple[list[int], dict[int, list[str]]]:
    """Build eid → sorted image path list mapping for the given split.

    Returns:
        eids:          ordered list of unique eids
        eid_to_images: eid → list of resolved image paths, sorted by style
                       (images[0] is always the lowest-style canonical image)

    Training uses all available styles (up to 8 for positives); validation
    should use images[0] only for deterministic evaluation.
    """
    ecg = pd.read_csv(manifest_path, low_memory=False)
    ecg["eid"] = pd.to_numeric(ecg["eid"], errors="coerce")
    ecg = ecg.dropna(subset=["eid"])
    if split:
        ecg = ecg[ecg["split"] == split]
    ecg["style"] = pd.to_numeric(ecg["style"], errors="coerce")
    ecg = ecg.sort_values(["eid", "style"]).reset_index(drop=True)

    def resolve(p: str) -> str:
        pp = Path(p)
        return str(pp) if pp.is_absolute() else str(project_root / pp)

    ecg["image"] = ecg["image"].map(resolve)

    eid_to_images: dict[int, list[str]] = {}
    for eid, grp in ecg.groupby("eid", sort=False):
        eid_to_images[int(eid)] = grp["image"].tolist()  # already sorted by style

    eids = sorted(eid_to_images.keys())
    return eids, eid_to_images


# ─────────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(clip_proj, log_temp, clin_encoder, vit, loader, optimizer, device, desc):
    clip_proj.train()
    losses = []
    for pixels, values, observed, _ in tqdm(loader, desc=desc, leave=False):
        pixels = pixels.to(device)
        values = values.to(device)
        observed = observed.to(device)
        optimizer.zero_grad(set_to_none=True)

        # ECG: raw ViT CLS → CLIP projection → L2-norm
        with torch.no_grad():
            cls_ecg, _ = vit.encode_raw(pixels)          # (B, 1024)
        z_ecg = F.normalize(clip_proj(cls_ecg), dim=-1)  # (B, d_clin)

        # Clinical: frozen encoder CLS → L2-norm (no additional projection)
        with torch.no_grad():
            cls_clin, _ = clin_encoder(values, observed)  # (B, d_clin)
        z_clin = F.normalize(cls_clin, dim=-1)

        loss = infonce_loss(z_ecg, z_clin, log_temp)
        loss.backward()
        nn.utils.clip_grad_norm_(list(clip_proj.parameters()) + [log_temp], 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def eval_epoch(clip_proj, log_temp, clin_encoder, vit, loader, device, desc):
    clip_proj.eval()
    losses = []
    for pixels, values, observed, _ in tqdm(loader, desc=desc, leave=False):
        pixels = pixels.to(device)
        values = values.to(device)
        observed = observed.to(device)
        cls_ecg, _ = vit.encode_raw(pixels)
        z_ecg = F.normalize(clip_proj(cls_ecg), dim=-1)
        cls_clin, _ = clin_encoder(values, observed)
        z_clin = F.normalize(cls_clin, dim=-1)
        losses.append(float(infonce_loss(z_ecg, z_clin, log_temp).item()))
    return float(np.mean(losses)) if losses else float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="CLIP cross-modal alignment: ECG ↔ clinical.")
    parser.add_argument("--config", default="modeling/configs/default.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    clip_cfg = cfg.get("clip_pretrain", {})
    clin_cfg = cfg["clinical_model"]

    batch_size = int(clip_cfg.get("batch_size", 256))
    lr = float(clip_cfg.get("learning_rate", 3e-4))
    wd = float(clip_cfg.get("weight_decay", 1e-4))
    epochs = int(clip_cfg.get("epochs", 20))
    patience = int(clip_cfg.get("patience", 5))
    num_workers = int(clip_cfg.get("num_workers", 4))
    feature_tag = str(clip_cfg.get("feature_tag", "clip_ecg_proj"))

    pulse_path = Path(cfg.get("ecg_model", {}).get("pulse_path", str(PULSE_PATH)))
    image_dir = resolve_path(project_root, cfg["inputs"].get("ecg_image_dir", ""))
    manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "ecg_image_manifest_balanced.csv"
    raw_clin_path = resolve_path(project_root, cfg["inputs"]["raw_clinical_features_csv"])
    ecg_clinical_path = resolve_path(project_root, cfg["inputs"]["ecg_clinical_csv"])

    seed_everything(int(cfg["split"]["seed"]))
    device = get_device(args.device)

    # ── Frozen clinical encoder ──────────────────────────────────────────────
    clin_encoder, preprocessor = load_frozen_clinical_encoder(cfg, project_root, device)
    d_clin = int(clin_cfg.get("d_model", 128))

    # ── Raw clinical features anchored to ECG-matched eids ───────────────────
    ecg_anchor = pd.read_csv(ecg_clinical_path, usecols=["eid"], low_memory=False)
    ecg_anchor["eid"] = pd.to_numeric(ecg_anchor["eid"], errors="coerce")
    ecg_anchor_eids = set(ecg_anchor.dropna(subset=["eid"])["eid"].astype(int))
    raw_clin = pd.read_csv(raw_clin_path, low_memory=False)
    raw_clin["eid"] = pd.to_numeric(raw_clin["eid"], errors="coerce")
    raw_clin = raw_clin.dropna(subset=["eid"]).reset_index(drop=True)
    raw_clin = raw_clin[raw_clin["eid"].astype(int).isin(ecg_anchor_eids)].reset_index(drop=True)
    # Filter to preprocessor feature columns + eid
    clin_cols = [c for c in preprocessor.feature_columns if c in raw_clin.columns]
    raw_clin = raw_clin[["eid"] + clin_cols]
    clin_values, clin_observed = preprocessor.transform(raw_clin)
    eid_to_clin_idx: dict[int, int] = {int(raw_clin.iloc[i]["eid"]): i for i in range(len(raw_clin))}
    print(
        f"[clip] ECG clinical anchor: {len(ecg_anchor_eids)} eids from {ecg_clinical_path}"
    )
    print(f"[clip] clinical features: {len(preprocessor.feature_columns)} cols, {len(raw_clin)} ECG-matched eids")

    # ── ECG datasets (eid-level, one image per eid) ──────────────────────────
    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)

    def make_clip_dataset(split: str) -> CLIPPairDataset:
        eids, eid_to_images = build_eid_images(manifest_path, split, project_root)
        eids = [eid for eid in eids if eid in eid_to_clin_idx]
        eid_to_images = {eid: eid_to_images[eid] for eid in eids}
        return CLIPPairDataset(
            eids=eids,
            eid_to_images=eid_to_images,
            clin_values=clin_values,
            clin_observed=clin_observed,
            eid_to_clin_idx=eid_to_clin_idx,
            processor=processor,
            random_style=(split == "train"),
        )

    train_ds = make_clip_dataset("train")
    val_ds = make_clip_dataset("val")
    print(f"[clip] train_eids={len(train_ds)}  val_eids={len(val_ds)}")

    if args.dry_run:
        return

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=device.type == "cuda")

    # ── Frozen PULSE ViT ─────────────────────────────────────────────────────
    print("[clip] loading PULSE vision tower ...")
    vit_encoder = ECGPulseEncoder(pulse_path, proj_dim=512, freeze_vit=True).to(device)
    for p in vit_encoder.parameters():
        p.requires_grad_(False)
    vit_encoder.eval()

    # ── ECG CLIP projection head (only trainable component) ──────────────────
    clip_proj = nn.Sequential(
        nn.Linear(VISION_DIM, d_clin),
        nn.LayerNorm(d_clin),
    ).to(device)
    log_temp = nn.Parameter(torch.zeros(1, device=device))  # temperature = exp(log_temp)

    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / f"clip_pretrain_{feature_tag}"
    out_root.mkdir(parents=True, exist_ok=True)
    best_path = out_root / "clip_best.pt"
    latest_path = out_root / "clip_latest.pt"
    history_path = out_root / "history.csv"

    trainable = list(clip_proj.parameters()) + [log_temp]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)

    best_val = float("inf")
    bad_epochs = 0
    start_epoch = 1

    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device)
        clip_proj.load_state_dict(ckpt["clip_proj"])
        log_temp.data = ckpt["log_temp"]
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt.get("best_val", best_val))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        print(f"[clip] resumed from epoch {start_epoch - 1}")

    print(f"[clip] trainable params: {sum(p.numel() for p in trainable):,}")
    print(f"[clip] batch_size={batch_size}  lr={lr}  epochs={epochs}  patience={patience}")

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_epoch(clip_proj, log_temp, clin_encoder, vit_encoder,
                                 train_loader, optimizer, device, f"clip train {epoch}")
        val_loss = eval_epoch(clip_proj, log_temp, clin_encoder, vit_encoder,
                              val_loader, device, f"clip val {epoch}")

        temp = float(log_temp.exp().item())
        append_csv(history_path, {"epoch": epoch, "train_loss": train_loss,
                                   "val_loss": val_loss, "temperature": temp})

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            bad_epochs = 0
            torch.save({"epoch": epoch, "clip_proj": clip_proj.state_dict(),
                        "log_temp": log_temp.data, "best_val": best_val,
                        "d_clin": d_clin, "vision_dim": VISION_DIM}, best_path)
        else:
            bad_epochs += 1

        torch.save({"epoch": epoch, "clip_proj": clip_proj.state_dict(),
                    "log_temp": log_temp.data, "optimizer": optimizer.state_dict(),
                    "best_val": best_val, "bad_epochs": bad_epochs}, latest_path)

        print(
            f"[clip][epoch {epoch}] train={train_loss:.4f}  val={val_loss:.4f}"
            f"  temp={temp:.3f}  best={best_val:.4f}  bad={bad_epochs}/{patience}",
            flush=True,
        )
        if bad_epochs >= patience:
            print(f"[clip] early stopping at epoch {epoch}")
            break

    print(f"[clip] best val loss={best_val:.4f}  saved: {best_path}")


if __name__ == "__main__":
    main()
