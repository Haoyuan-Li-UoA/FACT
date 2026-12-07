#!/usr/bin/env python3
"""ECG-only baseline: frozen PULSE vision tower + trainable projection + multitask head.

Sampling (inherited from ecg_image_manifest_balanced.csv):
  - positive eids (AF_5y=1 or IHD_5y=1): all 8 augmentation styles present
  - negative eids: 1 deterministically selected style

Evaluation is always eid-level: image-level scores are averaged per eid before
computing AUROC/AUPRC.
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

from modeling.ecdd.config import load_config, resolve_path          # noqa: E402
from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, ECGMultiTaskHead, ECGPulseEncoder  # noqa: E402


PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class ECGImageDataset(Dataset):
    """Load ECG images and return preprocessed tensors + multitask targets."""

    def __init__(
        self,
        df: pd.DataFrame,
        diseases: list[str],
        bins: list[float],
        image_root: Path,
        processor: CLIPImageProcessor,
        is_train: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.diseases = diseases
        self.bins = bins
        self.image_root = image_root
        self.processor = processor
        self.is_train = is_train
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

    def _load_image(self, rel_path: str) -> Image.Image:
        p = Path(rel_path)
        if p.is_absolute():
            full = p
        else:
            full = self.image_root / p
        return Image.open(full).convert("RGB")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = self._load_image(row["image"])
        pixel = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        targets = {
            "prevalent": torch.as_tensor(self.prevalent[idx], dtype=torch.float32),
            "incident": torch.as_tensor(self.incident[idx], dtype=torch.float32),
            "incident_mask": torch.as_tensor(self.incident_mask[idx], dtype=torch.float32),
            "onset": torch.as_tensor(self.onset[idx], dtype=torch.long),
        }
        return pixel, targets, int(row["eid"])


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
    onset_logits = outputs["onset_logits"]  # (B, D, K)
    onset_losses = []
    for j in range(onset_logits.shape[1]):
        valid = onset[:, j] >= 0
        if valid.any():
            onset_losses.append(nn.functional.cross_entropy(onset_logits[valid, j, :], onset[valid, j]))
    ce_onset = torch.stack(onset_losses).mean() if onset_losses else outputs["incident_logits"].sum() * 0.0
    total = float(lambdas["prevalent"]) * bce_prev + float(lambdas["incident"]) * bce_inc + float(lambdas["onset"]) * ce_onset
    return total, {
        "prev_loss": float(bce_prev.detach()),
        "inc_loss": float(bce_inc.detach()),
        "onset_loss": float(ce_onset.detach()),
    }


def make_weighted_sampler(df: pd.DataFrame, target_pos_frac: float) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler so training batches contain ~target_pos_frac positives.

    Weights: w_neg=1, w_pos = (target_pos_frac / (1-target_pos_frac)) * (n_neg/n_pos).
    Replacement=True; num_samples = len(df) to keep epoch length stable.
    """
    labels = df["is_positive_task_sample"].fillna(0).astype(int).to_numpy()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Cannot build sampler: n_pos={n_pos}, n_neg={n_neg}")
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(weights),
        replacement=True,
    )


def pos_weights_from_df(df, diseases):
    """Compute per-disease positive weights from the training split rows."""
    prev_w, inc_w = [], []
    for disease in diseases:
        col = f"years_to_{disease}"
        raw = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        y = pd.to_numeric(raw, errors="coerce").to_numpy(np.float32)
        prev = (np.isfinite(y) & (y <= 0)).astype(float)
        inc_mask = ~(np.isfinite(y) & (y <= 0))
        inc = (np.isfinite(y) & (y > 0)).astype(float)
        pos_p = prev.sum(); neg_p = len(prev) - pos_p
        pos_i = inc[inc_mask].sum(); neg_i = inc_mask.sum() - pos_i
        prev_w.append(neg_p / max(pos_p, 1.0))
        inc_w.append(neg_i / max(pos_i, 1.0))
    return {
        "prevalent": torch.tensor(prev_w, dtype=torch.float32),
        "incident": torch.tensor(inc_w, dtype=torch.float32),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(encoder, head, loader, optimizer, device, pos_weights, lambdas, desc):
    encoder.train()
    head.train()
    losses, parts_list = [], []
    for pixels, targets, _ in tqdm(loader, desc=desc, leave=False):
        pixels = pixels.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        z = encoder(pixels)
        outputs = head(z)
        loss, parts = multitask_loss(outputs, targets, pos_weights, lambdas)
        loss.backward()
        nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        parts_list.append(parts)
    mean_parts = {k: float(np.mean([p[k] for p in parts_list])) for k in parts_list[0]} if parts_list else {}
    return float(np.mean(losses)) if losses else float("nan"), mean_parts


@torch.no_grad()
def predict_epoch(encoder, head, loader, device, diseases):
    encoder.eval()
    head.eval()
    all_eids, prev_scores, inc_scores, onset_scores = [], [], [], []
    prev_labels, inc_labels, inc_masks, onset_labels = [], [], [], []
    for pixels, targets, eids in tqdm(loader, desc="predict", leave=False):
        pixels = pixels.to(device)
        z = encoder(pixels)
        outputs = head(z)
        all_eids.extend(eids if isinstance(eids, list) else eids.tolist())
        prev_scores.append(torch.sigmoid(outputs["prevalent_logits"]).cpu().numpy())
        inc_scores.append(torch.sigmoid(outputs["incident_logits"]).cpu().numpy())
        onset_scores.append(torch.softmax(outputs["onset_logits"], dim=-1).cpu().numpy())
        prev_labels.append(targets["prevalent"].numpy())
        inc_labels.append(targets["incident"].numpy())
        inc_masks.append(targets["incident_mask"].numpy())
        onset_labels.append(targets["onset"].numpy())
    return {
        "eid": np.array(all_eids),
        "prev_scores": np.concatenate(prev_scores),       # (N, D)
        "inc_scores": np.concatenate(inc_scores),
        "onset_scores": np.concatenate(onset_scores),     # (N, D, K)
        "prev_labels": np.concatenate(prev_labels),
        "inc_labels": np.concatenate(inc_labels),
        "inc_masks": np.concatenate(inc_masks),
        "onset_labels": np.concatenate(onset_labels),
    }


def safe_auc(y, p, kind="roc"):
    if len(np.unique(y.astype(int))) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def evaluate_eid_level(pred: dict, diseases: list[str]) -> dict[str, float]:
    """Aggregate image-level predictions to eid-level by averaging scores."""
    eids = pred["eid"]
    unique_eids = np.unique(eids)
    # Per-eid mean of scores; labels should be consistent so take max (or first)
    n_d = len(diseases)
    n_bins = int(pred["onset_scores"].shape[-1])
    eid_prev_score = np.zeros((len(unique_eids), n_d))
    eid_inc_score = np.zeros((len(unique_eids), n_d))
    eid_onset_score = np.zeros((len(unique_eids), n_d, n_bins))
    eid_prev_label = np.zeros((len(unique_eids), n_d))
    eid_inc_label = np.zeros((len(unique_eids), n_d))
    eid_inc_mask = np.zeros((len(unique_eids), n_d))
    eid_onset_label = np.full((len(unique_eids), n_d), -100)

    for i, eid in enumerate(unique_eids):
        mask = eids == eid
        eid_prev_score[i] = pred["prev_scores"][mask].mean(0)
        eid_inc_score[i] = pred["inc_scores"][mask].mean(0)
        eid_onset_score[i] = pred["onset_scores"][mask].mean(0)
        eid_prev_label[i] = pred["prev_labels"][mask][0]
        eid_inc_label[i] = pred["inc_labels"][mask][0]
        eid_inc_mask[i] = pred["inc_masks"][mask][0]
        eid_onset_label[i] = pred["onset_labels"][mask][0]

    metrics: dict[str, float] = {}
    for j, disease in enumerate(diseases):
        prev_y = eid_prev_label[:, j].astype(int)
        prev_p = eid_prev_score[:, j]
        inc_sel = eid_inc_mask[:, j].astype(bool)
        inc_y = eid_inc_label[inc_sel, j].astype(int)
        inc_p = eid_inc_score[inc_sel, j]
        onset_y = eid_onset_label[:, j].astype(int)
        onset_sel = onset_y >= 0
        onset_pred = eid_onset_score[:, j, :].argmax(axis=1)
        metrics[f"{disease}_prevalent_auroc"] = safe_auc(prev_y, prev_p)
        metrics[f"{disease}_prevalent_auprc"] = safe_auc(prev_y, prev_p, "pr")
        metrics[f"{disease}_incident_auroc"] = safe_auc(inc_y, inc_p)
        metrics[f"{disease}_incident_auprc"] = safe_auc(inc_y, inc_p, "pr")
        metrics[f"{disease}_onset_accuracy"] = (
            float((onset_pred[onset_sel] == onset_y[onset_sel]).mean()) if onset_sel.any() else float("nan")
        )
        metrics[f"{disease}_n_eids"] = int(len(unique_eids))
        metrics[f"{disease}_incident_positive_rate"] = float(inc_y.mean()) if len(inc_y) else float("nan")
        metrics[f"{disease}_onset_n_eids"] = int(onset_sel.sum())
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECG-only PULSE-based multitask model.")
    parser.add_argument("--config", default="modeling/configs/default.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    ecg_cfg = cfg.get("ecg_model", {})
    task_cfg = cfg["task"]
    diseases = list(task_cfg["diseases"])
    horizon = int(task_cfg["horizon_years"])
    strict_incident = bool(task_cfg.get("strict_incident", True))
    bins = finite_bins(ecg_cfg.get("onset_bins", cfg["clinical_model"].get("onset_bins", [0, 1, 3, 5, 10, "inf"])))

    proj_dim = int(ecg_cfg.get("proj_dim", 512))
    batch_size = int(ecg_cfg.get("batch_size", 64))
    lr = float(ecg_cfg.get("learning_rate", 3e-4))
    wd = float(ecg_cfg.get("weight_decay", 1e-4))
    epochs = int(ecg_cfg.get("epochs", 30))
    patience = int(ecg_cfg.get("patience", 6))
    min_delta = float(ecg_cfg.get("early_stop_min_delta", 5e-4))
    num_workers = int(ecg_cfg.get("num_workers", 4))
    dropout = float(ecg_cfg.get("dropout", 0.10))
    lambdas = ecg_cfg.get("multitask_loss_weights",
                          cfg["clinical_model"].get("multitask_loss_weights",
                                                    {"prevalent": 1.0, "incident": 1.0, "onset": 0.5}))
    freeze_vit = bool(ecg_cfg.get("freeze_vit", True))
    feature_tag = str(ecg_cfg.get("feature_tag", "pulse_frozen"))
    train_pos_frac = float(ecg_cfg.get("train_pos_frac", 0.0))

    pulse_path = Path(ecg_cfg.get("pulse_path", str(PULSE_PATH)))
    image_dir = resolve_path(project_root, cfg["inputs"].get("ecg_image_dir", ""))

    seed_everything(int(cfg["split"]["seed"]))
    device = get_device(args.device)

    manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "ecg_image_manifest_balanced.csv"
    df = pd.read_csv(manifest_path, low_memory=False)

    # Resolve image paths relative to project_root
    def resolve_image(p: str) -> str:
        pp = Path(p)
        if pp.is_absolute():
            return str(pp)
        return str(project_root / pp)

    df["image"] = df["image"].map(resolve_image)

    # Merge years_to_* labels from clinical_ecg_matched_manifest (not in image manifest)
    clinical_manifest_path = (
        resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "clinical_ecg_matched_manifest.csv"
    )
    years_cols = [f"years_to_{d}" for d in diseases]
    if clinical_manifest_path.exists():
        clin = pd.read_csv(clinical_manifest_path, usecols=["eid"] + years_cols, low_memory=False)
        clin["eid"] = pd.to_numeric(clin["eid"], errors="coerce")
        df["eid"] = pd.to_numeric(df["eid"], errors="coerce")
        df = df.merge(clin, on="eid", how="left")
    else:
        print(f"[ecg] WARNING: clinical manifest not found at {clinical_manifest_path}; onset bins will be empty")
        for c in years_cols:
            df[c] = float("nan")

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    print(f"[ecg] manifest={manifest_path}")
    print(f"[ecg] train_images={len(train_df)} val_images={len(val_df)} test_images={len(test_df)}")
    print(f"[ecg] train_eids={train_df['eid'].nunique()} val_eids={val_df['eid'].nunique()} test_eids={test_df['eid'].nunique()}")
    print(f"[ecg] diseases={diseases} horizon={horizon}y strict_incident={strict_incident}")
    print(f"[ecg] pulse_path={pulse_path} proj_dim={proj_dim} freeze_vit={freeze_vit}")

    if args.dry_run:
        return

    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)

    def make_loader(split_df, is_train):
        ds = ECGImageDataset(split_df, diseases, bins, image_dir, processor, is_train)
        if is_train and train_pos_frac > 0:
            sampler = make_weighted_sampler(split_df, train_pos_frac)
            return DataLoader(ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=device.type == "cuda")
        return DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                          num_workers=num_workers, pin_memory=device.type == "cuda")

    train_loader = make_loader(train_df, True)
    val_loader = make_loader(val_df, False)
    test_loader = make_loader(test_df, False)

    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / f"ecg_pulse_multitask_{feature_tag}"
    metric_root = resolve_path(project_root, cfg["outputs"]["metric_dir"])
    pred_root = resolve_path(project_root, cfg["outputs"]["prediction_dir"])
    for p in [out_root, metric_root, pred_root]:
        p.mkdir(parents=True, exist_ok=True)

    print("[ecg] loading PULSE vision tower ...")
    encoder = ECGPulseEncoder(pulse_path, proj_dim=proj_dim, freeze_vit=freeze_vit).to(device)
    head = ECGMultiTaskHead(proj_dim, n_diseases=len(diseases), n_onset_bins=len(bins) - 1, dropout=dropout).to(device)

    trainable = list(encoder.proj.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    if train_pos_frac > 0:
        # Sampler already balances classes; uniform loss weights avoid double-weighting
        n_d = len(diseases)
        pos_weights = {
            "prevalent": torch.ones(n_d, dtype=torch.float32),
            "incident": torch.ones(n_d, dtype=torch.float32),
        }
        print(f"[ecg] WeightedRandomSampler: target_pos_frac={train_pos_frac:.2f}, loss pos_weight=1.0")
    else:
        pos_weights = pos_weights_from_df(train_df, diseases)
        print("[ecg] no sampler; using class-frequency pos_weight in loss")
    history_path = out_root / "history.csv"
    best_path = out_root / "best.pt"
    latest_path = out_root / "latest.pt"

    best_score = -float("inf")
    bad_epochs = 0
    start_epoch = 1

    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device)
        encoder.proj.load_state_dict(ckpt["proj"])
        head.load_state_dict(ckpt["head"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", best_score))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        print(f"[ecg] resumed from epoch {start_epoch - 1}")

    encoder = encoder.to(device)
    head = head.to(device)

    for epoch in range(start_epoch, epochs + 1):
        train_loss, parts = train_epoch(encoder, head, train_loader, optimizer, device, pos_weights, lambdas,
                                        f"ecg train {epoch}")
        val_pred = predict_epoch(encoder, head, val_loader, device, diseases)
        val_metrics = evaluate_eid_level(val_pred, diseases)
        score = float(np.nanmean([val_metrics.get(f"{d}_incident_auroc", 0.5) for d in diseases]))

        row = {"epoch": epoch, "train_loss": train_loss, **parts,
               **{f"val_{k}": v for k, v in val_metrics.items()}}
        append_csv(history_path, row)

        improved = score > best_score + min_delta
        if improved:
            best_score = score
            bad_epochs = 0
            torch.save({"epoch": epoch, "proj": encoder.proj.state_dict(), "head": head.state_dict(),
                        "diseases": diseases, "proj_dim": proj_dim, "onset_bins": bins,
                        "best_score": best_score}, best_path)
        else:
            bad_epochs += 1

        torch.save({"epoch": epoch, "proj": encoder.proj.state_dict(), "head": head.state_dict(),
                    "optimizer": optimizer.state_dict(), "best_score": best_score, "bad_epochs": bad_epochs},
                   latest_path)

        print(
            f"[ecg][epoch {epoch}] loss={train_loss:.4f} | "
            + " ".join(f"{d}_inc_auroc={val_metrics.get(f'{d}_incident_auroc', float('nan')):.4f}" for d in diseases)
            + f" | mean={score:.4f} best={best_score:.4f} bad={bad_epochs}/{patience}",
            flush=True,
        )
        if bad_epochs >= patience:
            print(f"[ecg] early stopping at epoch {epoch}", flush=True)
            break

    # Final evaluation on best checkpoint
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        encoder.proj.load_state_dict(ckpt["proj"])
        head.load_state_dict(ckpt["head"])
        print(f"[ecg] loaded best from epoch {ckpt['epoch']}")

    all_metrics: dict[str, dict] = {}
    pred_frames: list[pd.DataFrame] = []
    for split, loader, split_df in [("train", train_loader, train_df),
                                     ("val", val_loader, val_df),
                                     ("test", test_loader, test_df)]:
        pred = predict_epoch(encoder, head, loader, device, diseases)
        metrics = evaluate_eid_level(pred, diseases)
        all_metrics[split] = metrics
        # Build eid-level prediction frame
        eids = pred["eid"]
        unique_eids = np.unique(eids)
        rows = []
        for eid in unique_eids:
            mask = eids == eid
            r = {"eid": int(eid), "split": split}
            for j, d in enumerate(diseases):
                r[f"{d}_incident_score"] = float(pred["inc_scores"][mask, j].mean())
                r[f"{d}_prevalent_score"] = float(pred["prev_scores"][mask, j].mean())
                onset_prob = pred["onset_scores"][mask, j, :].mean(0)
                r[f"{d}_onset_pred_bin"] = int(onset_prob.argmax())
                r[f"{d}_onset_confidence"] = float(onset_prob.max())
                r[f"{d}_incident_label"] = int(pred["inc_labels"][mask, j][0])
                r[f"{d}_prevalent_label"] = int(pred["prev_labels"][mask, j][0])
                r[f"{d}_onset_label"] = int(pred["onset_labels"][mask, j][0])
            rows.append(r)
        pred_frames.append(pd.DataFrame(rows))

    save_json(metric_root / f"ecg_pulse_multitask_{feature_tag}_metrics.json", all_metrics)
    pd.concat(pred_frames, ignore_index=True).to_csv(
        pred_root / f"ecg_pulse_multitask_{feature_tag}_predictions.csv", index=False
    )
    print("[ecg] test metrics:")
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[ecg] saved: {out_root}")


if __name__ == "__main__":
    main()
