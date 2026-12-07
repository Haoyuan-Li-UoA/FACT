#!/usr/bin/env python3
"""Stage 3: ECG-clinical fusion fine-tuning.

Both ECG encoder (PULSE ViT, frozen) and clinical encoder (frozen from MAE) serve as
fixed feature extractors. The downstream model trains a lightweight fusion head over:
cross-attention interaction features, CLIP-pretrained ECG projection features, and
the clinical encoder CLS feature.

ECG patch tokens → Query
Clinical per-feature tokens → Key, Value
→ F_v = softmax((Î W_q)(Ĉ W_k)^T / √d) · (Ĉ W_v)  → mean-pool → multitask head
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.clinical_setmae import ClinicalPreprocessor, MissingAwareFeatureEncoder
from modeling.ecdd.config import load_config, resolve_path
from modeling.ecdd.fusion import FusionMultiTaskModel
from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, ECGPulseEncoder, VISION_DIM
from modeling.scripts.train_clip_pretrain import load_frozen_clinical_encoder

PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class FusionDataset(Dataset):
    """Returns (pixel_values, clin_values, clin_observed, targets, eid).

    Mirrors ECGImageDataset but also provides clinical features per eid.
    Clinical features are looked up by eid from pre-computed arrays.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        clin_values: np.ndarray,          # (N_unique_eids, n_features)
        clin_observed: np.ndarray,
        eid_to_clin_idx: dict[int, int],
        diseases: list[str],
        bins: list[float],
        image_root: Path,
        processor: CLIPImageProcessor,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.clin_values = clin_values
        self.clin_observed = clin_observed
        self.eid_to_clin_idx = eid_to_clin_idx
        self.diseases = diseases
        self.bins = bins
        self.image_root = image_root
        self.processor = processor
        self._make_targets()

    def _make_targets(self) -> None:
        n, d = len(self.df), len(self.diseases)
        cutoffs = np.asarray(self.bins[1:], dtype=np.float32)
        self.prevalent = np.zeros((n, d), dtype=np.float32)
        self.incident = np.zeros((n, d), dtype=np.float32)
        self.incident_mask = np.ones((n, d), dtype=np.float32)
        self.onset = np.full((n, d), -100, dtype=np.int64)
        for j, disease in enumerate(self.diseases):
            col = f"years_to_{disease}"
            raw = self.df[col] if col in self.df.columns else pd.Series(np.nan, index=self.df.index)
            y = pd.to_numeric(raw, errors="coerce").to_numpy(np.float32)
            prev = np.isfinite(y) & (y <= 0)
            inc = np.isfinite(y) & (y > 0)
            self.prevalent[:, j] = prev.astype(np.float32)
            self.incident[:, j] = inc.astype(np.float32)
            self.incident_mask[:, j] = (~prev).astype(np.float32)
            self.onset[inc, j] = np.searchsorted(cutoffs, y[inc]).astype(np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        eid = int(row["eid"])

        p = Path(row["image"])
        full = p if p.is_absolute() else self.image_root / p
        img = Image.open(full).convert("RGB")
        pixel = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)

        cidx = self.eid_to_clin_idx[eid]
        clin_val = torch.as_tensor(self.clin_values[cidx], dtype=torch.float32)
        clin_obs = torch.as_tensor(self.clin_observed[cidx], dtype=torch.float32)

        targets = {
            "prevalent": torch.as_tensor(self.prevalent[idx], dtype=torch.float32),
            "incident": torch.as_tensor(self.incident[idx], dtype=torch.float32),
            "incident_mask": torch.as_tensor(self.incident_mask[idx], dtype=torch.float32),
            "onset": torch.as_tensor(self.onset[idx], dtype=torch.long),
        }
        return pixel, clin_val, clin_obs, targets, eid


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def finite_bins(raw: list) -> list[float]:
    out = [float("inf") if str(x).lower() in {"inf", "infinity"} else float(x) for x in raw]
    if not math.isinf(out[-1]):
        out.append(float("inf"))
    return out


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


def load_clip_projection(cfg: dict, project_root: Path, device: torch.device) -> tuple[nn.Module, int, Path]:
    """Load the latest CLIP-pretrained ECG projection for downstream fusion."""
    clip_cfg = cfg.get("clip_pretrain", {})
    clip_tag = str(clip_cfg.get("feature_tag", "clip_ecg_proj"))
    model_dir = resolve_path(project_root, cfg["outputs"]["model_dir"])
    ckpt_path = model_dir / f"clip_pretrain_{clip_tag}" / "clip_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing CLIP pretrain checkpoint: {ckpt_path}. "
            "Run train_clip_pretrain.py before train_fusion.py."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    d_clin = int(ckpt.get("d_clin", cfg["clinical_model"].get("d_model", 128)))
    clip_proj = nn.Sequential(
        nn.Linear(VISION_DIM, d_clin),
        nn.LayerNorm(d_clin),
    ).to(device)
    clip_proj.load_state_dict(ckpt["clip_proj"])
    for p in clip_proj.parameters():
        p.requires_grad_(False)
    clip_proj.eval()
    return clip_proj, d_clin, ckpt_path


def load_clinical_multitask_checkpoint(cfg: dict, project_root: Path, device: torch.device) -> tuple[dict, Path]:
    clin_cfg = cfg["clinical_model"]
    feature_tag = str(clin_cfg["feature_tag"])
    model_dir = resolve_path(project_root, cfg["outputs"]["model_dir"])
    ckpt_path = model_dir / f"clinical_setmae_multitask_{feature_tag}" / "multitask_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing clinical multitask checkpoint: {ckpt_path}")
    return torch.load(ckpt_path, map_location=device), ckpt_path


def multitask_loss(outputs, targets, pos_weights, lambdas):
    prev = targets["prevalent"]
    inc = targets["incident"]
    inc_mask = targets["incident_mask"]
    onset = targets["onset"]
    pw_prev = pos_weights["prevalent"].to(prev.device)
    pw_inc = pos_weights["incident"].to(inc.device)
    bce_prev = nn.functional.binary_cross_entropy_with_logits(
        outputs["prevalent_logits"], prev, pos_weight=pw_prev, reduction="mean"
    )
    raw_inc = nn.functional.binary_cross_entropy_with_logits(
        outputs["incident_logits"], inc, pos_weight=pw_inc, reduction="none"
    )
    bce_inc = (raw_inc * inc_mask).sum() / inc_mask.sum().clamp_min(1.0)
    onset_logits = outputs["onset_logits"]
    onset_losses = []
    for j in range(onset_logits.shape[1]):
        valid = onset[:, j] >= 0
        if valid.any():
            onset_losses.append(nn.functional.cross_entropy(onset_logits[valid, j, :], onset[valid, j]))
    ce_onset = torch.stack(onset_losses).mean() if onset_losses else outputs["incident_logits"].sum() * 0.0
    total = (float(lambdas["prevalent"]) * bce_prev
             + float(lambdas["incident"]) * bce_inc
             + float(lambdas["onset"]) * ce_onset)
    return total, {"prev_loss": float(bce_prev.detach()),
                   "inc_loss": float(bce_inc.detach()),
                   "onset_loss": float(ce_onset.detach())}


def pos_weights_from_df(df, diseases):
    prev_w, inc_w = [], []
    for disease in diseases:
        col = f"years_to_{disease}"
        raw = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        y = pd.to_numeric(raw, errors="coerce").to_numpy(np.float32)
        prev = (np.isfinite(y) & (y <= 0)).astype(float)
        inc_mask_arr = ~(np.isfinite(y) & (y <= 0))
        inc = (np.isfinite(y) & (y > 0)).astype(float)
        prev_w.append((len(prev) - prev.sum()) / max(prev.sum(), 1.0))
        inc_w.append((inc_mask_arr.sum() - inc[inc_mask_arr].sum()) / max(inc[inc_mask_arr].sum(), 1.0))
    return {"prevalent": torch.tensor(prev_w, dtype=torch.float32),
            "incident": torch.tensor(inc_w, dtype=torch.float32)}


def make_weighted_sampler(df: pd.DataFrame, target_pos_frac: float) -> WeightedRandomSampler:
    labels = df["is_positive_task_sample"].fillna(0).astype(int).to_numpy()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Cannot build sampler: n_pos={n_pos}, n_neg={n_neg}")
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def safe_auc(y, p, kind="roc"):
    if len(np.unique(y.astype(int))) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def evaluate_eid_level(pred: dict, diseases: list[str]) -> dict[str, float]:
    eids = pred["eid"]
    unique_eids = np.unique(eids)
    n_d = len(diseases)
    eid_prev_score = np.zeros((len(unique_eids), n_d))
    eid_inc_score = np.zeros((len(unique_eids), n_d))
    eid_prev_label = np.zeros((len(unique_eids), n_d))
    eid_inc_label = np.zeros((len(unique_eids), n_d))
    eid_inc_mask = np.zeros((len(unique_eids), n_d))
    for i, eid in enumerate(unique_eids):
        mask = eids == eid
        eid_prev_score[i] = pred["prev_scores"][mask].mean(0)
        eid_inc_score[i] = pred["inc_scores"][mask].mean(0)
        eid_prev_label[i] = pred["prev_labels"][mask][0]
        eid_inc_label[i] = pred["inc_labels"][mask][0]
        eid_inc_mask[i] = pred["inc_masks"][mask][0]
    metrics: dict[str, float] = {}
    for j, disease in enumerate(diseases):
        prev_y = eid_prev_label[:, j].astype(int)
        inc_sel = eid_inc_mask[:, j].astype(bool)
        inc_y = eid_inc_label[inc_sel, j].astype(int)
        metrics[f"{disease}_prevalent_auroc"] = safe_auc(prev_y, eid_prev_score[:, j])
        metrics[f"{disease}_prevalent_auprc"] = safe_auc(prev_y, eid_prev_score[:, j], "pr")
        metrics[f"{disease}_incident_auroc"] = safe_auc(inc_y, eid_inc_score[inc_sel, j])
        metrics[f"{disease}_incident_auprc"] = safe_auc(inc_y, eid_inc_score[inc_sel, j], "pr")
        metrics[f"{disease}_n_eids"] = int(len(unique_eids))
        metrics[f"{disease}_incident_positive_rate"] = float(inc_y.mean()) if len(inc_y) else float("nan")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device, pos_weights, lambdas, desc):
    model.fusion.train()
    model.shared_mlp.train()
    model.prevalent_head.train()
    model.incident_head.train()
    model.onset_head.train()
    losses, parts_list = [], []
    for pixels, clin_val, clin_obs, targets, _ in tqdm(loader, desc=desc, leave=False):
        pixels = pixels.to(device)
        clin_val = clin_val.to(device)
        clin_obs = clin_obs.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        outputs = model(pixels, clin_val, clin_obs)
        loss, parts = multitask_loss(outputs, targets, pos_weights, lambdas)
        loss.backward()
        nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        parts_list.append(parts)
    mean_parts = {k: float(np.mean([p[k] for p in parts_list])) for k in parts_list[0]} if parts_list else {}
    return float(np.mean(losses)) if losses else float("nan"), mean_parts


@torch.no_grad()
def predict_epoch(model, loader, device, diseases):
    model.eval()
    all_eids, prev_scores, inc_scores = [], [], []
    prev_labels, inc_labels, inc_masks = [], [], []
    for pixels, clin_val, clin_obs, targets, eids in tqdm(loader, desc="predict", leave=False):
        pixels = pixels.to(device)
        clin_val = clin_val.to(device)
        clin_obs = clin_obs.to(device)
        outputs = model(pixels, clin_val, clin_obs)
        all_eids.extend(eids if isinstance(eids, list) else eids.tolist())
        prev_scores.append(torch.sigmoid(outputs["prevalent_logits"]).cpu().numpy())
        inc_scores.append(torch.sigmoid(outputs["incident_logits"]).cpu().numpy())
        prev_labels.append(targets["prevalent"].numpy())
        inc_labels.append(targets["incident"].numpy())
        inc_masks.append(targets["incident_mask"].numpy())
    return {
        "eid": np.array(all_eids),
        "prev_scores": np.concatenate(prev_scores),
        "inc_scores": np.concatenate(inc_scores),
        "prev_labels": np.concatenate(prev_labels),
        "inc_labels": np.concatenate(inc_labels),
        "inc_masks": np.concatenate(inc_masks),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECG-clinical fusion model (Stage 3).")
    parser.add_argument("--config", default="modeling/configs/default.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    fusion_cfg = cfg.get("fusion_model", {})
    task_cfg = cfg["task"]
    diseases = list(task_cfg["diseases"])
    bins = finite_bins(fusion_cfg.get("onset_bins",
                                      cfg["clinical_model"].get("onset_bins", [0, 1, 3, 5, 10, "inf"])))

    d_attn = int(fusion_cfg.get("d_attn", 256))
    batch_size = int(fusion_cfg.get("batch_size", 64))
    lr = float(fusion_cfg.get("learning_rate", 3e-4))
    wd = float(fusion_cfg.get("weight_decay", 1e-4))
    epochs = int(fusion_cfg.get("epochs", 30))
    patience = int(fusion_cfg.get("patience", 6))
    min_delta = float(fusion_cfg.get("early_stop_min_delta", 5e-4))
    num_workers = int(fusion_cfg.get("num_workers", 4))
    dropout = float(fusion_cfg.get("dropout", 0.10))
    train_pos_frac = float(fusion_cfg.get("train_pos_frac", 0.30))
    use_clinical_cls = bool(fusion_cfg.get("use_clinical_cls", True))
    clinical_logit_residual = bool(fusion_cfg.get("clinical_logit_residual", False))
    residual_scale = float(fusion_cfg.get("residual_scale", 0.10))
    lambdas = fusion_cfg.get("multitask_loss_weights",
                             cfg["clinical_model"].get("multitask_loss_weights",
                                                       {"prevalent": 1.0, "incident": 1.0, "onset": 0.5}))
    feature_tag = str(fusion_cfg.get("feature_tag", "clip_crossattn"))
    pulse_path = Path(cfg.get("ecg_model", {}).get("pulse_path", str(PULSE_PATH)))
    image_dir = resolve_path(project_root, cfg["inputs"].get("ecg_image_dir", ""))

    seed_everything(int(cfg["split"]["seed"]))
    device = get_device(args.device)

    # ── Frozen clinical encoder + preprocessor ───────────────────────────────
    clin_encoder, preprocessor = load_frozen_clinical_encoder(cfg, project_root, device)

    # ── Raw clinical features ────────────────────────────────────────────────
    raw_clin_path = resolve_path(project_root, cfg["inputs"]["raw_clinical_features_csv"])
    ecg_clinical_path = resolve_path(project_root, cfg["inputs"]["ecg_clinical_csv"])
    ecg_anchor = pd.read_csv(ecg_clinical_path, usecols=["eid"], low_memory=False)
    ecg_anchor["eid"] = pd.to_numeric(ecg_anchor["eid"], errors="coerce")
    ecg_anchor_eids = set(ecg_anchor.dropna(subset=["eid"])["eid"].astype(int))
    raw_clin = pd.read_csv(raw_clin_path, low_memory=False)
    raw_clin["eid"] = pd.to_numeric(raw_clin["eid"], errors="coerce")
    raw_clin = raw_clin.dropna(subset=["eid"]).reset_index(drop=True)
    raw_clin = raw_clin[raw_clin["eid"].astype(int).isin(ecg_anchor_eids)].reset_index(drop=True)
    clin_cols = [c for c in preprocessor.feature_columns if c in raw_clin.columns]
    raw_clin = raw_clin[["eid"] + clin_cols]
    clin_values, clin_observed = preprocessor.transform(raw_clin)
    eid_to_clin_idx: dict[int, int] = {int(raw_clin.iloc[i]["eid"]): i for i in range(len(raw_clin))}
    print(
        f"[fusion] ECG clinical anchor: {len(ecg_anchor_eids)} eids from {ecg_clinical_path}"
    )
    print(f"[fusion] clinical: {len(preprocessor.feature_columns)} features, {len(raw_clin)} ECG-matched eids")

    # ── ECG image manifest ───────────────────────────────────────────────────
    manifest_path = (resolve_path(project_root, cfg["outputs"]["manifest_dir"])
                     / "ecg_image_manifest_balanced.csv")
    ecg_df = pd.read_csv(manifest_path, low_memory=False)
    ecg_df["eid"] = pd.to_numeric(ecg_df["eid"], errors="coerce")
    ecg_df = ecg_df.dropna(subset=["eid"])

    def resolve_image(p: str) -> str:
        pp = Path(p)
        return str(pp) if pp.is_absolute() else str(project_root / pp)

    ecg_df["image"] = ecg_df["image"].map(resolve_image)

    # Merge years_to_* from clinical ECG manifest
    clin_ecg_path = (resolve_path(project_root, cfg["outputs"]["manifest_dir"])
                     / "clinical_ecg_matched_manifest.csv")
    years_cols = [f"years_to_{d}" for d in diseases]
    if clin_ecg_path.exists():
        cm = pd.read_csv(clin_ecg_path, usecols=["eid"] + years_cols, low_memory=False)
        cm["eid"] = pd.to_numeric(cm["eid"], errors="coerce")
        ecg_df = ecg_df.merge(cm, on="eid", how="left")
    else:
        for c in years_cols:
            ecg_df[c] = float("nan")

    ecg_df = ecg_df[ecg_df["eid"].astype(int).isin(eid_to_clin_idx)].reset_index(drop=True)

    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)

    def make_loader(split_str: str, is_train: bool) -> DataLoader:
        split_df = ecg_df[ecg_df["split"] == split_str].copy().reset_index(drop=True)
        ds = FusionDataset(split_df, clin_values, clin_observed, eid_to_clin_idx,
                           diseases, bins, image_dir, processor)
        if is_train and train_pos_frac > 0:
            sampler = make_weighted_sampler(split_df, train_pos_frac)
            return DataLoader(ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=device.type == "cuda")
        return DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                          num_workers=num_workers, pin_memory=device.type == "cuda")

    train_loader = make_loader("train", True)
    val_loader = make_loader("val", False)
    test_loader = make_loader("test", False)

    train_df = ecg_df[ecg_df["split"] == "train"]
    print(f"[fusion] train={len(train_df)}  val={len(ecg_df[ecg_df['split']=='val'])}  "
          f"test={len(ecg_df[ecg_df['split']=='test'])}")
    print(
        f"[fusion] d_attn={d_attn}  train_pos_frac={train_pos_frac}  "
        f"use_clinical_cls={use_clinical_cls}  clinical_logit_residual={clinical_logit_residual}  "
        f"batch={batch_size}"
    )

    if args.dry_run:
        return

    # ── Frozen PULSE ViT ─────────────────────────────────────────────────────
    print("[fusion] loading PULSE vision tower ...")
    ecg_encoder = ECGPulseEncoder(pulse_path, proj_dim=512, freeze_vit=True).to(device)
    for p in ecg_encoder.parameters():
        p.requires_grad_(False)
    ecg_encoder.eval()

    # ── CLIP-pretrained ECG projection ───────────────────────────────────────
    print("[fusion] loading CLIP-pretrained ECG projection ...")
    ecg_clip_proj, ecg_clip_dim, clip_ckpt_path = load_clip_projection(cfg, project_root, device)
    print(f"[fusion] loaded CLIP projection: {clip_ckpt_path} (dim={ecg_clip_dim})")

    # ── Fusion model ─────────────────────────────────────────────────────────
    model = FusionMultiTaskModel(
        ecg_encoder=ecg_encoder,
        clin_encoder=clin_encoder,
        ecg_clip_proj=ecg_clip_proj,
        ecg_clip_dim=ecg_clip_dim,
        d_attn=d_attn,
        n_diseases=len(diseases),
        n_onset_bins=len(bins) - 1,
        dropout=dropout,
        use_clinical_cls=use_clinical_cls,
        clinical_logit_residual=clinical_logit_residual,
        residual_scale=residual_scale,
    ).to(device)
    clinical_ckpt_path = None
    if clinical_logit_residual:
        clinical_ckpt, clinical_ckpt_path = load_clinical_multitask_checkpoint(cfg, project_root, device)
        model.load_clinical_heads(clinical_ckpt["model"])
        print(
            f"[fusion] loaded frozen clinical-only heads: {clinical_ckpt_path} "
            f"(initial residual_scale={residual_scale})"
        )

    trainable = model.trainable_parameters()
    print(f"[fusion] trainable params: {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)

    if train_pos_frac > 0:
        n_d = len(diseases)
        pos_weights = {"prevalent": torch.ones(n_d, dtype=torch.float32),
                       "incident": torch.ones(n_d, dtype=torch.float32)}
        print(f"[fusion] WeightedRandomSampler: target_pos_frac={train_pos_frac:.2f}, loss pos_weight=1.0")
    else:
        pos_weights = pos_weights_from_df(train_df, diseases)

    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / f"fusion_multitask_{feature_tag}"
    metric_root = resolve_path(project_root, cfg["outputs"]["metric_dir"])
    pred_root = resolve_path(project_root, cfg["outputs"]["prediction_dir"])
    for p in [out_root, metric_root, pred_root]:
        p.mkdir(parents=True, exist_ok=True)

    best_path = out_root / "best.pt"
    latest_path = out_root / "latest.pt"
    history_path = out_root / "history.csv"
    best_score = -float("inf")
    bad_epochs = 0
    start_epoch = 1

    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device)
        model.fusion.load_state_dict(ckpt["fusion"])
        model.shared_mlp.load_state_dict(ckpt["shared_mlp"])
        model.prevalent_head.load_state_dict(ckpt["prevalent_head"])
        model.incident_head.load_state_dict(ckpt["incident_head"])
        model.onset_head.load_state_dict(ckpt["onset_head"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", best_score))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        print(f"[fusion] resumed from epoch {start_epoch - 1}")

    def save_ckpt(path: Path, include_optimizer: bool = False, **extra):
        state = {
            "fusion": model.fusion.state_dict(),
            "shared_mlp": model.shared_mlp.state_dict(),
            "prevalent_head": model.prevalent_head.state_dict(),
            "incident_head": model.incident_head.state_dict(),
            "onset_head": model.onset_head.state_dict(),
            "clip_projection_checkpoint": str(clip_ckpt_path),
            "ecg_clip_dim": ecg_clip_dim,
            "diseases": diseases,
            "d_attn": d_attn,
            "use_clinical_cls": use_clinical_cls,
            "clinical_logit_residual": clinical_logit_residual,
            "clinical_checkpoint": str(clinical_ckpt_path) if clinical_ckpt_path is not None else None,
            "n_features": clin_encoder.n_features,
            **extra,
        }
        if include_optimizer:
            state["optimizer"] = optimizer.state_dict()
        torch.save(state, path)

    for epoch in range(start_epoch, epochs + 1):
        train_loss, parts = train_epoch(model, train_loader, optimizer, device,
                                        pos_weights, lambdas, f"fusion train {epoch}")
        val_pred = predict_epoch(model, val_loader, device, diseases)
        val_metrics = evaluate_eid_level(val_pred, diseases)
        score = float(np.nanmean([val_metrics.get(f"{d}_incident_auroc", 0.5) for d in diseases]))

        append_csv(history_path, {"epoch": epoch, "train_loss": train_loss, **parts,
                                   **{f"val_{k}": v for k, v in val_metrics.items()}})

        improved = score > best_score + min_delta
        if improved:
            best_score = score
            bad_epochs = 0
            save_ckpt(best_path, epoch=epoch, best_score=best_score)
        else:
            bad_epochs += 1

        save_ckpt(latest_path, include_optimizer=True, epoch=epoch,
                  best_score=best_score, bad_epochs=bad_epochs)

        print(
            f"[fusion][epoch {epoch}] loss={train_loss:.4f} | "
            + " ".join(f"{d}_inc_auroc={val_metrics.get(f'{d}_incident_auroc', float('nan')):.4f}"
                       for d in diseases)
            + f" | mean={score:.4f} best={best_score:.4f} bad={bad_epochs}/{patience}",
            flush=True,
        )
        if bad_epochs >= patience:
            print(f"[fusion] early stopping at epoch {epoch}")
            break

    # ── Final evaluation ──────────────────────────────────────────────────────
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.fusion.load_state_dict(ckpt["fusion"])
        model.shared_mlp.load_state_dict(ckpt["shared_mlp"])
        model.prevalent_head.load_state_dict(ckpt["prevalent_head"])
        model.incident_head.load_state_dict(ckpt["incident_head"])
        model.onset_head.load_state_dict(ckpt["onset_head"])
        print(f"[fusion] loaded best from epoch {ckpt['epoch']}")

    all_metrics: dict[str, dict] = {}
    pred_frames: list[pd.DataFrame] = []
    for split, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        pred = predict_epoch(model, loader, device, diseases)
        metrics = evaluate_eid_level(pred, diseases)
        all_metrics[split] = metrics
        eids = pred["eid"]
        rows = []
        for eid in np.unique(eids):
            mask = eids == eid
            r = {"eid": int(eid), "split": split}
            for j, d in enumerate(diseases):
                r[f"{d}_incident_score"] = float(pred["inc_scores"][mask, j].mean())
                r[f"{d}_prevalent_score"] = float(pred["prev_scores"][mask, j].mean())
                r[f"{d}_incident_label"] = int(pred["inc_labels"][mask, j][0])
                r[f"{d}_prevalent_label"] = int(pred["prev_labels"][mask, j][0])
            rows.append(r)
        pred_frames.append(pd.DataFrame(rows))

    save_json(metric_root / f"fusion_multitask_{feature_tag}_metrics.json", all_metrics)
    pd.concat(pred_frames, ignore_index=True).to_csv(
        pred_root / f"fusion_multitask_{feature_tag}_predictions.csv", index=False
    )
    print("[fusion] test metrics:")
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[fusion] saved: {out_root}")


if __name__ == "__main__":
    main()
