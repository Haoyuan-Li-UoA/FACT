#!/usr/bin/env python3
"""Train PULSE vision-tower LoRA for ECG classification or clinical residual learning.

Modes:
  classification:
    ECG LoRA encoder directly predicts prevalent / incident / onset labels.

  residual:
    Frozen clinical scores are used as the base logits:
        final_logits = clinical_logits + residual_scale * ecg_delta_logits
    The ECG LoRA branch learns only the delta. A small L2 penalty discourages
    unnecessary movement away from the clinical baseline.

  gated_residual:
    Frozen clinical scores are used as the base logits, but each task learns a
    small gate:
        final_logits = clinical_logits + residual_scale * gate * ecg_delta_logits
    Gate bias is initialized below zero so the model starts close to the
    clinical baseline and only opens the ECG correction when validation supports it.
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

from modeling.ecdd.config import load_config, resolve_path
from modeling.ecdd.pulse_encoder import CLIP_VIT_ID, ECGMultiTaskHead, ECGPulseEncoder


PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")


class LoRALinear(nn.Module):
    """Minimal LoRA wrapper for nn.Linear without external PEFT dependency."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base(x)
        delta = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return base + delta * self.scaling


class ECGResidualGate(nn.Module):
    """Task-wise gates for conservative clinical-base residual fusion."""

    def __init__(self, in_dim: int, n_diseases: int, dropout: float = 0.10, init_bias: float = -4.0) -> None:
        super().__init__()
        hidden = max(in_dim // 4, 64)
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.prevalent_gate = nn.Linear(hidden, n_diseases)
        self.incident_gate = nn.Linear(hidden, n_diseases)
        nn.init.constant_(self.prevalent_gate.bias, float(init_bias))
        nn.init.constant_(self.incident_gate.bias, float(init_bias))

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(z)
        return {
            "prevalent_gate": torch.sigmoid(self.prevalent_gate(h)),
            "incident_gate": torch.sigmoid(self.incident_gate(h)),
        }


def finite_bins(raw: list) -> list[float]:
    out = [float("inf") if str(x).lower() in {"inf", "infinity"} else float(x) for x in raw]
    if not math.isinf(out[-1]):
        out.append(float("inf"))
    return out


def logit_from_prob(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.clip(x.astype(np.float32), eps, 1.0 - eps)
    return np.log(x / (1.0 - x)).astype(np.float32)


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


class ECGLoRADataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        diseases: list[str],
        bins: list[float],
        image_root: Path,
        processor: CLIPImageProcessor,
        clinical_scores: pd.DataFrame | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.diseases = diseases
        self.bins = bins
        self.image_root = image_root
        self.processor = processor
        self.clinical_lookup: dict[int, np.ndarray] = {}
        if clinical_scores is not None:
            needed = ["eid"] + [f"{d}_{t}_score" for d in diseases for t in ["prevalent", "incident"]]
            cs = clinical_scores[[c for c in needed if c in clinical_scores.columns]].copy()
            cs["eid"] = pd.to_numeric(cs["eid"], errors="coerce")
            cs = cs.dropna(subset=["eid"]).drop_duplicates("eid")
            for _, row in cs.iterrows():
                vals = []
                for d in diseases:
                    vals.append(row.get(f"{d}_prevalent_score", np.nan))
                for d in diseases:
                    vals.append(row.get(f"{d}_incident_score", np.nan))
                self.clinical_lookup[int(row["eid"])] = logit_from_prob(np.asarray(vals, dtype=np.float32))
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
        targets = {
            "prevalent": torch.as_tensor(self.prevalent[idx], dtype=torch.float32),
            "incident": torch.as_tensor(self.incident[idx], dtype=torch.float32),
            "incident_mask": torch.as_tensor(self.incident_mask[idx], dtype=torch.float32),
            "onset": torch.as_tensor(self.onset[idx], dtype=torch.long),
        }
        base = self.clinical_lookup.get(eid)
        if base is None:
            base = np.zeros(len(self.diseases) * 2, dtype=np.float32)
        return pixel, targets, int(eid), torch.as_tensor(base, dtype=torch.float32)


def make_weighted_sampler(df: pd.DataFrame, target_pos_frac: float) -> WeightedRandomSampler:
    labels = df["is_positive_task_sample"].fillna(0).astype(int).to_numpy()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Cannot build sampler: n_pos={n_pos}, n_neg={n_neg}")
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def multitask_loss(
    outputs,
    targets,
    pos_weights,
    lambdas,
    delta_l2: torch.Tensor | None = None,
    delta_l2_weight: float = 0.0,
    gate_l1: torch.Tensor | None = None,
    gate_l1_weight: float = 0.0,
):
    prev = targets["prevalent"]
    inc = targets["incident"]
    inc_mask = targets["incident_mask"]
    onset = targets["onset"]
    pw_prev = pos_weights["prevalent"].to(prev.device)
    pw_inc = pos_weights["incident"].to(inc.device)
    bce_prev = nn.functional.binary_cross_entropy_with_logits(outputs["prevalent_logits"], prev, pos_weight=pw_prev)
    raw_inc = nn.functional.binary_cross_entropy_with_logits(
        outputs["incident_logits"], inc, pos_weight=pw_inc, reduction="none"
    )
    bce_inc = (raw_inc * inc_mask).sum() / inc_mask.sum().clamp_min(1.0)
    onset_losses = []
    onset_logits = outputs["onset_logits"]
    for j in range(onset_logits.shape[1]):
        valid = onset[:, j] >= 0
        if valid.any():
            onset_losses.append(nn.functional.cross_entropy(onset_logits[valid, j, :], onset[valid, j]))
    ce_onset = torch.stack(onset_losses).mean() if onset_losses else outputs["incident_logits"].sum() * 0.0
    reg = delta_l2.mean() if delta_l2 is not None else outputs["incident_logits"].sum() * 0.0
    gate_reg = gate_l1.mean() if gate_l1 is not None else outputs["incident_logits"].sum() * 0.0
    total = (
        float(lambdas["prevalent"]) * bce_prev
        + float(lambdas["incident"]) * bce_inc
        + float(lambdas["onset"]) * ce_onset
        + float(delta_l2_weight) * reg
        + float(gate_l1_weight) * gate_reg
    )
    return total, {
        "prev_loss": float(bce_prev.detach()),
        "inc_loss": float(bce_inc.detach()),
        "onset_loss": float(ce_onset.detach()),
        "delta_l2": float(reg.detach()),
        "gate_l1": float(gate_reg.detach()),
    }


def merge_base_logits(delta_outputs: dict[str, torch.Tensor], base_logits: torch.Tensor, residual_scale: float, n_diseases: int):
    base_prev = base_logits[:, :n_diseases]
    base_inc = base_logits[:, n_diseases:n_diseases * 2]
    return {
        "prevalent_logits": base_prev + float(residual_scale) * delta_outputs["prevalent_logits"],
        "incident_logits": base_inc + float(residual_scale) * delta_outputs["incident_logits"],
        "onset_logits": delta_outputs["onset_logits"],
    }


def merge_gated_base_logits(
    delta_outputs: dict[str, torch.Tensor],
    gate_outputs: dict[str, torch.Tensor],
    base_logits: torch.Tensor,
    residual_scale: float,
    n_diseases: int,
):
    base_prev = base_logits[:, :n_diseases]
    base_inc = base_logits[:, n_diseases:n_diseases * 2]
    prev_gate = gate_outputs["prevalent_gate"]
    inc_gate = gate_outputs["incident_gate"]
    return {
        "prevalent_logits": base_prev + float(residual_scale) * prev_gate * delta_outputs["prevalent_logits"],
        "incident_logits": base_inc + float(residual_scale) * inc_gate * delta_outputs["incident_logits"],
        "onset_logits": delta_outputs["onset_logits"],
    }


def train_epoch(
    encoder,
    head,
    gate_head,
    loader,
    optimizer,
    device,
    pos_weights,
    lambdas,
    mode,
    residual_scale,
    delta_l2_weight,
    gate_l1_weight,
    desc,
):
    encoder.train()
    head.train()
    losses, parts_list = [], []
    for pixels, targets, _, base_logits in tqdm(loader, desc=desc, leave=False):
        pixels = pixels.to(device)
        base_logits = base_logits.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        z = encoder(pixels)
        delta = head(z)
        if mode == "residual":
            outputs = merge_base_logits(delta, base_logits, residual_scale, delta["prevalent_logits"].shape[1])
            delta_l2 = delta["prevalent_logits"].pow(2).mean(dim=1) + delta["incident_logits"].pow(2).mean(dim=1)
            gate_l1 = None
        elif mode == "gated_residual":
            gates = gate_head(z)
            outputs = merge_gated_base_logits(delta, gates, base_logits, residual_scale, delta["prevalent_logits"].shape[1])
            delta_l2 = (
                (gates["prevalent_gate"] * delta["prevalent_logits"]).pow(2).mean(dim=1)
                + (gates["incident_gate"] * delta["incident_logits"]).pow(2).mean(dim=1)
            )
            gate_l1 = gates["prevalent_gate"].mean(dim=1) + gates["incident_gate"].mean(dim=1)
        else:
            outputs = delta
            delta_l2 = None
            gate_l1 = None
        loss, parts = multitask_loss(
            outputs, targets, pos_weights, lambdas, delta_l2, delta_l2_weight, gate_l1, gate_l1_weight
        )
        loss.backward()
        modules = [encoder, head] + ([gate_head] if gate_head is not None else [])
        trainable = [p for m in modules for p in m.parameters() if p.requires_grad]
        nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        parts_list.append(parts)
    mean_parts = {k: float(np.mean([p[k] for p in parts_list])) for k in parts_list[0]} if parts_list else {}
    return float(np.mean(losses)) if losses else float("nan"), mean_parts


@torch.no_grad()
def predict_epoch(encoder, head, gate_head, loader, device, diseases, mode, residual_scale):
    encoder.eval()
    head.eval()
    all_eids, prev_scores, inc_scores, onset_scores = [], [], [], []
    prev_labels, inc_labels, inc_masks, onset_labels = [], [], [], []
    for pixels, targets, eids, base_logits in tqdm(loader, desc="predict", leave=False):
        pixels = pixels.to(device)
        base_logits = base_logits.to(device)
        z = encoder(pixels)
        delta = head(z)
        if mode == "residual":
            outputs = merge_base_logits(delta, base_logits, residual_scale, len(diseases))
        elif mode == "gated_residual":
            outputs = merge_gated_base_logits(delta, gate_head(z), base_logits, residual_scale, len(diseases))
        else:
            outputs = delta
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
        "prev_scores": np.concatenate(prev_scores),
        "inc_scores": np.concatenate(inc_scores),
        "onset_scores": np.concatenate(onset_scores),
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
    eids = pred["eid"]
    unique_eids = np.unique(eids)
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
        inc_sel = eid_inc_mask[:, j].astype(bool)
        inc_y = eid_inc_label[inc_sel, j].astype(int)
        onset_y = eid_onset_label[:, j].astype(int)
        onset_sel = onset_y >= 0
        onset_pred = eid_onset_score[:, j, :].argmax(axis=1)
        metrics[f"{disease}_prevalent_auroc"] = safe_auc(prev_y, eid_prev_score[:, j])
        metrics[f"{disease}_prevalent_auprc"] = safe_auc(prev_y, eid_prev_score[:, j], "pr")
        metrics[f"{disease}_incident_auroc"] = safe_auc(inc_y, eid_inc_score[inc_sel, j])
        metrics[f"{disease}_incident_auprc"] = safe_auc(inc_y, eid_inc_score[inc_sel, j], "pr")
        metrics[f"{disease}_onset_accuracy"] = (
            float((onset_pred[onset_sel] == onset_y[onset_sel]).mean()) if onset_sel.any() else float("nan")
        )
        metrics[f"{disease}_n_eids"] = int(len(unique_eids))
        metrics[f"{disease}_incident_positive_rate"] = float(inc_y.mean()) if len(inc_y) else float("nan")
    return metrics


def pos_weights_uniform(diseases: list[str]) -> dict[str, torch.Tensor]:
    n_d = len(diseases)
    return {"prevalent": torch.ones(n_d, dtype=torch.float32), "incident": torch.ones(n_d, dtype=torch.float32)}


def apply_lora(encoder: ECGPulseEncoder, rank: int, alpha: int, dropout: float):
    replaced = 0
    for layer in encoder.vit.vision_model.encoder.layers:
        for name in ["q_proj", "v_proj"]:
            base = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRALinear(base, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
    trainable = sum(p.numel() for p in encoder.vit.parameters() if p.requires_grad)
    total = sum(p.numel() for p in encoder.vit.parameters())
    print(f"[ecg-lora] inserted LoRA modules: {replaced}; vision trainable={trainable:,}/{total:,}")
    return encoder


def lora_state_dict(encoder: ECGPulseEncoder) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in encoder.vit.state_dict().items() if "lora_" in k}


def load_lora_state_dict(encoder: ECGPulseEncoder, state: dict[str, torch.Tensor]) -> None:
    current = encoder.vit.state_dict()
    current.update(state)
    encoder.vit.load_state_dict(current, strict=False)


def load_data(cfg: dict, project_root: Path, diseases: list[str]) -> pd.DataFrame:
    manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "ecg_image_manifest_balanced.csv"
    df = pd.read_csv(manifest_path, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce")
    def resolve_image(p: str) -> str:
        pp = Path(p)
        return str(pp) if pp.is_absolute() else str(project_root / pp)
    df["image"] = df["image"].map(resolve_image)
    clinical_manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "clinical_ecg_matched_manifest.csv"
    years_cols = [f"years_to_{d}" for d in diseases]
    clin = pd.read_csv(clinical_manifest_path, usecols=["eid"] + years_cols, low_memory=False)
    clin["eid"] = pd.to_numeric(clin["eid"], errors="coerce")
    return df.merge(clin, on="eid", how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PULSE vision LoRA for ECG classification or residual learning.")
    parser.add_argument("--config", default="modeling/configs/lowq_residual_fusion.yaml")
    parser.add_argument("--mode", choices=["classification", "residual", "gated_residual"], required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--feature-tag", default=None)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--residual-scale", type=float, default=0.10)
    parser.add_argument("--delta-l2-weight", type=float, default=0.01)
    parser.add_argument("--gate-l1-weight", type=float, default=0.01)
    parser.add_argument("--gate-init-bias", type=float, default=-4.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--clinical-pred",
        default="modeling/outputs/predictions/clinical_setmae_on_ecg_matched_split_predictions.csv",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    ecg_cfg = cfg.get("ecg_model", {})
    task_cfg = cfg["task"]
    diseases = list(task_cfg["diseases"])
    bins = finite_bins(ecg_cfg.get("onset_bins", cfg["clinical_model"].get("onset_bins", [0, 1, 3, 5, 10, "inf"])))
    batch_size = int(args.batch_size or ecg_cfg.get("batch_size", 64))
    lr = float(ecg_cfg.get("lora_learning_rate", 1e-4))
    wd = float(ecg_cfg.get("weight_decay", 1e-4))
    epochs = int(ecg_cfg.get("lora_epochs", 20))
    patience = int(ecg_cfg.get("patience", 6))
    min_delta = float(ecg_cfg.get("early_stop_min_delta", 5e-4))
    num_workers = int(ecg_cfg.get("num_workers", 4))
    dropout = float(ecg_cfg.get("dropout", 0.10))
    train_pos_frac = float(ecg_cfg.get("train_pos_frac", 0.30))
    lambdas = ecg_cfg.get("multitask_loss_weights", {"prevalent": 1.0, "incident": 1.0, "onset": 0.5})
    pulse_path = Path(ecg_cfg.get("pulse_path", str(PULSE_PATH)))
    image_dir = resolve_path(project_root, cfg["inputs"].get("ecg_image_dir", ""))
    feature_tag = args.feature_tag or f"pulse_lora_{args.mode}_r{args.rank}"

    seed_everything(int(cfg["split"]["seed"]))
    device = get_device(args.device)
    df = load_data(cfg, project_root, diseases)
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    clinical_scores = pd.read_csv(args.clinical_pred, low_memory=False) if args.mode in {"residual", "gated_residual"} else None

    print(f"[ecg-lora] mode={args.mode} feature_tag={feature_tag}")
    print(f"[ecg-lora] images train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print(f"[ecg-lora] eids train={train_df.eid.nunique()} val={val_df.eid.nunique()} test={test_df.eid.nunique()}")
    print(f"[ecg-lora] rank={args.rank} alpha={args.lora_alpha} dropout={args.lora_dropout}")
    if args.mode in {"residual", "gated_residual"}:
        print(f"[ecg-lora] residual_scale={args.residual_scale} delta_l2_weight={args.delta_l2_weight}")
    if args.mode == "gated_residual":
        print(f"[ecg-lora] gate_l1_weight={args.gate_l1_weight} gate_init_bias={args.gate_init_bias}")
    if args.dry_run:
        return

    processor = CLIPImageProcessor.from_pretrained(CLIP_VIT_ID)
    def make_loader(split_df, is_train):
        ds = ECGLoRADataset(split_df, diseases, bins, image_dir, processor, clinical_scores)
        if is_train and train_pos_frac > 0:
            return DataLoader(
                ds, batch_size=batch_size, sampler=make_weighted_sampler(split_df, train_pos_frac),
                num_workers=num_workers, pin_memory=device.type == "cuda",
            )
        return DataLoader(ds, batch_size=batch_size, shuffle=is_train, num_workers=num_workers, pin_memory=device.type == "cuda")

    train_loader = make_loader(train_df, True)
    val_loader = make_loader(val_df, False)
    test_loader = make_loader(test_df, False)

    print("[ecg-lora] loading PULSE vision tower ...")
    encoder = ECGPulseEncoder(pulse_path, proj_dim=int(ecg_cfg.get("proj_dim", 512)), freeze_vit=True).to(device)
    if args.gradient_checkpointing and hasattr(encoder.vit, "gradient_checkpointing_enable"):
        encoder.vit.gradient_checkpointing_enable()
        print("[ecg-lora] enabled ViT gradient checkpointing")
    encoder = apply_lora(encoder, args.rank, args.lora_alpha, args.lora_dropout).to(device)
    head = ECGMultiTaskHead(encoder.proj_dim, n_diseases=len(diseases), n_onset_bins=len(bins) - 1, dropout=dropout).to(device)
    gate_head = None
    if args.mode == "gated_residual":
        gate_head = ECGResidualGate(
            encoder.proj_dim,
            n_diseases=len(diseases),
            dropout=dropout,
            init_bias=args.gate_init_bias,
        ).to(device)

    modules = [encoder, head] + ([gate_head] if gate_head is not None else [])
    trainable = [p for m in modules for p in m.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    pos_weights = pos_weights_uniform(diseases)
    print(f"[ecg-lora] trainable params={sum(p.numel() for p in trainable):,}")
    print(f"[ecg-lora] WeightedRandomSampler target_pos_frac={train_pos_frac:.2f}, loss pos_weight=1.0")

    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / f"ecg_lora_multitask_{feature_tag}"
    metric_root = resolve_path(project_root, cfg["outputs"]["metric_dir"])
    pred_root = resolve_path(project_root, cfg["outputs"]["prediction_dir"])
    for p in [out_root, metric_root, pred_root]:
        p.mkdir(parents=True, exist_ok=True)
    history_path = out_root / "history.csv"
    best_path = out_root / "best.pt"
    latest_path = out_root / "latest.pt"

    best_score = -float("inf")
    bad_epochs = 0
    start_epoch = 1
    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device)
        load_lora_state_dict(encoder, ckpt["lora"])
        encoder.proj.load_state_dict(ckpt["proj"])
        head.load_state_dict(ckpt["head"])
        if gate_head is not None and "gate_head" in ckpt:
            gate_head.load_state_dict(ckpt["gate_head"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", best_score))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        print(f"[ecg-lora] resumed from epoch {start_epoch - 1}")

    for epoch in range(start_epoch, epochs + 1):
        train_loss, parts = train_epoch(
            encoder, head, gate_head, train_loader, optimizer, device, pos_weights, lambdas,
            args.mode, args.residual_scale, args.delta_l2_weight, args.gate_l1_weight,
            f"ecg-lora {args.mode} train {epoch}",
        )
        val_pred = predict_epoch(encoder, head, gate_head, val_loader, device, diseases, args.mode, args.residual_scale)
        val_metrics = evaluate_eid_level(val_pred, diseases)
        if args.mode == "gated_residual":
            score_keys = [f"{d}_{task}_auroc" for d in diseases for task in ["prevalent", "incident"]]
        else:
            score_keys = [f"{d}_incident_auroc" for d in diseases]
        score = float(np.nanmean([val_metrics.get(k, 0.5) for k in score_keys]))
        append_csv(history_path, {"epoch": epoch, "train_loss": train_loss, **parts, **{f"val_{k}": v for k, v in val_metrics.items()}})
        improved = score > best_score + min_delta
        if improved:
            best_score = score
            bad_epochs = 0
            torch.save({
                "epoch": epoch,
                "lora": lora_state_dict(encoder),
                "proj": encoder.proj.state_dict(),
                "head": head.state_dict(),
                "gate_head": gate_head.state_dict() if gate_head is not None else None,
                "mode": args.mode,
                "feature_tag": feature_tag,
                "diseases": diseases,
                "onset_bins": bins,
                "best_score": best_score,
            }, best_path)
        else:
            bad_epochs += 1
        torch.save({
            "epoch": epoch,
            "lora": lora_state_dict(encoder),
            "proj": encoder.proj.state_dict(),
            "head": head.state_dict(),
            "gate_head": gate_head.state_dict() if gate_head is not None else None,
            "optimizer": optimizer.state_dict(),
            "best_score": best_score,
            "bad_epochs": bad_epochs,
        }, latest_path)
        print(
            f"[ecg-lora][epoch {epoch}] loss={train_loss:.4f} | "
            + " ".join(f"{d}_inc_auroc={val_metrics.get(f'{d}_incident_auroc', float('nan')):.4f}" for d in diseases)
            + f" | mean={score:.4f} best={best_score:.4f} bad={bad_epochs}/{patience}",
            flush=True,
        )
        if bad_epochs >= patience:
            print(f"[ecg-lora] early stopping at epoch {epoch}")
            break

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        load_lora_state_dict(encoder, ckpt["lora"])
        encoder.proj.load_state_dict(ckpt["proj"])
        head.load_state_dict(ckpt["head"])
        if gate_head is not None and ckpt.get("gate_head") is not None:
            gate_head.load_state_dict(ckpt["gate_head"])
        print(f"[ecg-lora] loaded best from epoch {ckpt['epoch']}")

    all_metrics, pred_frames = {}, []
    for split, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        pred = predict_epoch(encoder, head, gate_head, loader, device, diseases, args.mode, args.residual_scale)
        all_metrics[split] = evaluate_eid_level(pred, diseases)
        rows = []
        eids = pred["eid"]
        for eid in np.unique(eids):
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

    save_json(metric_root / f"ecg_lora_multitask_{feature_tag}_metrics.json", all_metrics)
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_root / f"ecg_lora_multitask_{feature_tag}_predictions.csv", index=False)
    print("[ecg-lora] test metrics:")
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[ecg-lora] saved: {out_root}")


if __name__ == "__main__":
    main()
