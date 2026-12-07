#!/usr/bin/env python3
"""Clinical Set-MAE pretraining + prevalent/incident/onset downstream training."""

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
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.clinical_setmae import (  # noqa: E402
    ClinicalArrayDataset,
    ClinicalMultiTaskModel,
    ClinicalPreprocessor,
    ClinicalSetMAE,
    MissingAwareFeatureEncoder,
)
from modeling.ecdd.config import load_config, resolve_path  # noqa: E402
from modeling.ecdd.features import clinical_feature_columns  # noqa: E402


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_encoder(n_features: int, cfg: dict) -> MissingAwareFeatureEncoder:
    return MissingAwareFeatureEncoder(
        n_features=n_features,
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        dropout=float(cfg["dropout"]),
    )


def finite_bins(raw_bins: list[float]) -> list[float]:
    bins = []
    for x in raw_bins:
        if isinstance(x, str) and x.lower() in {"inf", "infinity"}:
            bins.append(float("inf"))
        else:
            bins.append(float(x))
    if not math.isinf(bins[-1]):
        bins.append(float("inf"))
    return bins


def make_multitask_targets(df: pd.DataFrame, diseases: list[str], bins: list[float]) -> dict[str, np.ndarray]:
    n = len(df)
    d = len(diseases)
    prevalent = np.zeros((n, d), dtype=np.float32)
    incident = np.zeros((n, d), dtype=np.float32)
    incident_mask = np.ones((n, d), dtype=np.float32)
    onset = np.full((n, d), -100, dtype=np.int64)

    cutoffs = np.asarray(bins[1:], dtype=np.float32)
    for j, disease in enumerate(diseases):
        y = pd.to_numeric(df[f"years_to_{disease}"], errors="coerce").to_numpy(dtype=np.float32)
        prev = np.isfinite(y) & (y <= 0)
        inc = np.isfinite(y) & (y > 0)
        prevalent[:, j] = prev.astype(np.float32)
        incident[:, j] = inc.astype(np.float32)
        incident_mask[:, j] = (~prev).astype(np.float32)
        onset[inc, j] = np.searchsorted(cutoffs, y[inc], side="left").astype(np.int64)

    return {
        "prevalent": prevalent,
        "incident": incident,
        "incident_mask": incident_mask,
        "onset": onset,
    }


class ClinicalMultiTaskDataset(Dataset):
    def __init__(self, values: np.ndarray, observed: np.ndarray, targets: dict[str, np.ndarray]) -> None:
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.observed = torch.as_tensor(observed, dtype=torch.float32)
        self.targets = {
            "prevalent": torch.as_tensor(targets["prevalent"], dtype=torch.float32),
            "incident": torch.as_tensor(targets["incident"], dtype=torch.float32),
            "incident_mask": torch.as_tensor(targets["incident_mask"], dtype=torch.float32),
            "onset": torch.as_tensor(targets["onset"], dtype=torch.long),
        }

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, idx: int):
        return self.values[idx], self.observed[idx], {k: v[idx] for k, v in self.targets.items()}


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_history(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def plot_history(csv_path: Path, out_path: Path, title: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not csv_path.exists():
        return
    hist = pd.read_csv(csv_path)
    if hist.empty or "epoch" not in hist.columns:
        return
    metric_cols = [c for c in hist.columns if c != "epoch" and pd.api.types.is_numeric_dtype(hist[c])]
    if not metric_cols:
        return
    plt.figure(figsize=(10, 6))
    for col in metric_cols:
        if hist[col].notna().any():
            plt.plot(hist["epoch"], hist[col], label=col)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def make_mae_loaders(preprocessor, train_df, val_df, batch_size, workers):
    train_x, train_m = preprocessor.transform(train_df)
    val_x, val_m = preprocessor.transform(val_df)
    train_loader = DataLoader(
        ClinicalArrayDataset(train_x, train_m),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        ClinicalArrayDataset(val_x, val_m),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def split_mae_pretrain_df(df: pd.DataFrame, val_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    n_val = max(1, int(round(len(df) * val_frac)))
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    return df.iloc[train_idx].copy(), df.iloc[val_idx].copy()


def load_audit_excluded_features(cfg: dict, project_root: Path) -> list[str]:
    """Return features flagged by the leakage audit, or [] if the audit hasn't run yet."""
    audit_dir = resolve_path(project_root, cfg["outputs"].get("audit_dir", "modeling/outputs/audits"))
    flagged_path = audit_dir / "clinical_single_feature_flagged_features_test.txt"
    if not flagged_path.exists():
        return []
    text = flagged_path.read_text(encoding="utf-8").strip()
    return [f for f in text.splitlines() if f.strip()]


def load_mae_pretraining_frame(
    cfg: dict,
    project_root: Path,
    downstream_df: pd.DataFrame,
    diseases: list[str],
    extra_exclude: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], str]:
    model_cfg = cfg["clinical_model"]
    source = str(model_cfg.get("pretrain_source", "downstream_train"))
    if source == "all_ukb_raw":
        path = resolve_path(project_root, cfg["inputs"]["raw_clinical_features_csv"])
        mae_df = pd.read_csv(path, low_memory=False)
        feature_source = "all_ukb_raw"
    elif source == "downstream_all":
        mae_df = downstream_df.copy()
        feature_source = "downstream_all"
    else:
        mae_df = downstream_df[downstream_df["split"] == "train"].copy()
        feature_source = "downstream_train"
    features = clinical_feature_columns(mae_df, diseases=diseases, extra_exclude=extra_exclude or [])
    return mae_df, features, feature_source


def make_multitask_loader(preprocessor, df, diseases, bins, batch_size, workers, shuffle):
    values, observed = preprocessor.transform(df)
    targets = make_multitask_targets(df, diseases, bins)
    return DataLoader(
        ClinicalMultiTaskDataset(values, observed, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def mae_epoch(model, loader, optimizer, device, desc: str) -> float:
    model.train(optimizer is not None)
    losses = []
    iterator = tqdm(loader, desc=desc, leave=False)
    for values, observed in iterator:
        values = values.to(device)
        observed = observed.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        recon, mae_mask = model(values, observed)
        loss = ((((recon - values) ** 2) * mae_mask).sum() / mae_mask.sum().clamp_min(1.0))
        if optimizer is not None:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)
        iterator.set_postfix(loss=f"{loss_value:.4f}")
    return float(np.mean(losses)) if losses else float("nan")


def multitask_loss(outputs, targets, pos_weights, lambdas):
    prevalent = targets["prevalent"]
    incident = targets["incident"]
    incident_mask = targets["incident_mask"]
    onset = targets["onset"]
    bce_prev = nn.functional.binary_cross_entropy_with_logits(
        outputs["prevalent_logits"], prevalent, pos_weight=pos_weights["prevalent"], reduction="mean"
    )
    incident_raw = nn.functional.binary_cross_entropy_with_logits(
        outputs["incident_logits"], incident, pos_weight=pos_weights["incident"], reduction="none"
    )
    bce_incident = (incident_raw * incident_mask).sum() / incident_mask.sum().clamp_min(1.0)
    onset_losses = []
    for j in range(outputs["onset_logits"].shape[1]):
        valid = onset[:, j] >= 0
        if valid.any():
            onset_losses.append(nn.functional.cross_entropy(outputs["onset_logits"][valid, j, :], onset[valid, j]))
    ce_onset = torch.stack(onset_losses).mean() if onset_losses else outputs["incident_logits"].sum() * 0.0
    total = (
        float(lambdas["prevalent"]) * bce_prev
        + float(lambdas["incident"]) * bce_incident
        + float(lambdas["onset"]) * ce_onset
    )
    return total, {
        "prevalent_loss": float(bce_prev.detach().cpu()),
        "incident_loss": float(bce_incident.detach().cpu()),
        "onset_loss": float(ce_onset.detach().cpu()),
    }


def train_multitask_epoch(model, loader, optimizer, device, pos_weights, lambdas, desc):
    model.train()
    losses = []
    parts = []
    iterator = tqdm(loader, desc=desc, leave=False)
    for values, observed, targets in iterator:
        values = values.to(device)
        observed = observed.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        outputs = model(values, observed)
        loss, part = multitask_loss(outputs, targets, pos_weights, lambdas)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        value = float(loss.detach().cpu())
        losses.append(value)
        parts.append(part)
        iterator.set_postfix(loss=f"{value:.4f}")
    mean_parts = {k: float(np.mean([p[k] for p in parts])) for k in parts[0]} if parts else {}
    return float(np.mean(losses)) if losses else float("nan"), mean_parts


@torch.no_grad()
def predict_multitask(model, loader, device):
    model.eval()
    collected = {
        "prevalent": [],
        "incident": [],
        "onset": [],
        "prevalent_y": [],
        "incident_y": [],
        "incident_mask_y": [],
        "onset_y": [],
    }
    for values, observed, targets in tqdm(loader, desc="predict", leave=False):
        outputs = model(values.to(device), observed.to(device))
        collected["prevalent"].append(torch.sigmoid(outputs["prevalent_logits"]).cpu().numpy())
        collected["incident"].append(torch.sigmoid(outputs["incident_logits"]).cpu().numpy())
        collected["onset"].append(torch.softmax(outputs["onset_logits"], dim=-1).cpu().numpy())
        for key in ["prevalent", "incident", "incident_mask", "onset"]:
            collected[f"{key}_y"].append(targets[key].cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in collected.items()}


def safe_auc(y, p, kind="roc"):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def evaluate_multitask(model, loader, device, diseases):
    pred = predict_multitask(model, loader, device)
    metrics = {}
    for j, disease in enumerate(diseases):
        prev_y = pred["prevalent_y"][:, j].astype(int)
        prev_p = pred["prevalent"][:, j]
        inc_mask = pred["incident_mask_y"][:, j].astype(bool)
        inc_y = pred["incident_y"][inc_mask, j].astype(int)
        inc_p = pred["incident"][inc_mask, j]
        onset_y = pred["onset_y"][:, j]
        onset_valid = onset_y >= 0
        onset_pred = pred["onset"][:, j, :].argmax(axis=1)
        metrics[f"{disease}_prevalent_auroc"] = safe_auc(prev_y, prev_p, "roc")
        metrics[f"{disease}_prevalent_auprc"] = safe_auc(prev_y, prev_p, "pr")
        metrics[f"{disease}_incident_auroc"] = safe_auc(inc_y, inc_p, "roc")
        metrics[f"{disease}_incident_auprc"] = safe_auc(inc_y, inc_p, "pr")
        metrics[f"{disease}_onset_accuracy"] = float((onset_pred[onset_valid] == onset_y[onset_valid]).mean()) if onset_valid.any() else float("nan")
        metrics[f"{disease}_prevalent_rate"] = float(prev_y.mean())
        metrics[f"{disease}_incident_rate"] = float(inc_y.mean()) if len(inc_y) else float("nan")
    return metrics, pred


def pos_weights_from_df(df, diseases):
    targets = make_multitask_targets(df, diseases, [0, 1, 3, 5, 10, float("inf")])
    prevalent = targets["prevalent"]
    incident = targets["incident"]
    incident_mask = targets["incident_mask"]
    prev_weights = []
    inc_weights = []
    for j in range(len(diseases)):
        pos = prevalent[:, j].sum()
        neg = len(prevalent) - pos
        prev_weights.append(neg / max(pos, 1.0))
        valid = incident_mask[:, j] > 0
        pos = incident[valid, j].sum()
        neg = valid.sum() - pos
        inc_weights.append(neg / max(pos, 1.0))
    return {
        "prevalent": torch.tensor(prev_weights, dtype=torch.float32),
        "incident": torch.tensor(inc_weights, dtype=torch.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train clinical Set-MAE + prevalent/incident/onset multitask model.")
    parser.add_argument("--config", default="modeling/configs/default.yaml")
    parser.add_argument("--mode", default="all", choices=["pretrain", "downstream", "all"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    model_cfg = cfg["clinical_model"]
    diseases = list(cfg["task"]["diseases"])
    bins = finite_bins(model_cfg.get("onset_bins", [0, 1, 3, 5, 10, "inf"]))
    seed_everything(int(cfg["split"]["seed"]))
    device = get_device(args.device)

    manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "clinical_full_manifest.csv"
    df = pd.read_csv(manifest_path, low_memory=False)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    audit_excluded = load_audit_excluded_features(cfg, project_root)
    if audit_excluded:
        print(f"[clinical-multitask] audit-excluded {len(audit_excluded)} features: "
              f"{audit_excluded[:8]}{'...' if len(audit_excluded) > 8 else ''}")
    mae_df, features, pretrain_source = load_mae_pretraining_frame(
        cfg, project_root, df, diseases, extra_exclude=audit_excluded
    )
    mae_train_df, mae_val_df = split_mae_pretrain_df(
        mae_df,
        val_frac=float(model_cfg.get("pretrain_val_frac", 0.05)),
        seed=int(cfg["split"]["seed"]),
    )

    feature_tag = str(model_cfg.get("feature_tag", "default"))
    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / f"clinical_setmae_multitask_{feature_tag}"
    metric_root = resolve_path(project_root, cfg["outputs"]["metric_dir"])
    pred_root = resolve_path(project_root, cfg["outputs"]["prediction_dir"])
    fig_root = resolve_path(project_root, cfg["outputs"].get("figure_dir", "modeling/outputs/figures"))
    for p in [out_root, metric_root, pred_root, fig_root]:
        p.mkdir(parents=True, exist_ok=True)

    print(f"[clinical-multitask] manifest={manifest_path}")
    print(f"[clinical-multitask] mode={args.mode} resume={args.resume} device={device}")
    print(f"[clinical-multitask] diseases={diseases} onset_bins={bins}")
    print(f"[clinical-multitask] downstream_rows={len(df)} split={df['split'].value_counts().to_dict()}")
    print(
        f"[clinical-multitask] mae_pretrain_source={pretrain_source} "
        f"mae_rows={len(mae_df)} mae_train={len(mae_train_df)} mae_val={len(mae_val_df)} features={len(features)}"
    )
    if args.dry_run:
        return

    preprocessor_path = out_root / "preprocessor.json"
    if args.resume and preprocessor_path.exists():
        preprocessor = ClinicalPreprocessor.load(preprocessor_path)
    else:
        preprocessor = ClinicalPreprocessor.fit(mae_train_df, features)
        preprocessor.save(preprocessor_path)

    encoder = build_encoder(len(preprocessor.feature_columns), model_cfg).to(device)
    mae_model = ClinicalSetMAE(encoder, mask_ratio=float(model_cfg["mask_ratio"])).to(device)
    mae_latest = out_root / "setmae_latest.pt"
    mae_best = out_root / "setmae_best.pt"
    mae_history = out_root / "setmae_history.csv"
    start_epoch = 1
    best_val = float("inf")
    if args.resume and mae_latest.exists():
        ckpt = torch.load(mae_latest, map_location=device)
        mae_model.load_state_dict(ckpt["model"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt.get("best_val", best_val))
        print(f"[clinical-multitask] resumed Set-MAE from epoch {start_epoch - 1}")

    if args.mode in {"pretrain", "all"}:
        train_mae_loader, val_mae_loader = make_mae_loaders(
            preprocessor, mae_train_df, mae_val_df, int(model_cfg["batch_size"]), int(model_cfg["num_workers"])
        )
        optimizer = torch.optim.AdamW(
            mae_model.parameters(), lr=float(model_cfg["learning_rate"]), weight_decay=float(model_cfg["weight_decay"])
        )
        if args.resume and mae_latest.exists() and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        for epoch in range(start_epoch, int(model_cfg["pretrain_epochs"]) + 1):
            train_loss = mae_epoch(mae_model, train_mae_loader, optimizer, device, f"set-mae train {epoch}")
            with torch.no_grad():
                val_loss = mae_epoch(mae_model, val_mae_loader, None, device, f"set-mae val {epoch}")
            row = {"epoch": epoch, "train_mae_loss": train_loss, "val_mae_loss": val_loss}
            append_history(mae_history, row)
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"epoch": epoch, "encoder": encoder.state_dict(), "features": preprocessor.feature_columns, "best_val": best_val}, mae_best)
            torch.save({"epoch": epoch, "model": mae_model.state_dict(), "optimizer": optimizer.state_dict(), "best_val": best_val}, mae_latest)
            plot_history(mae_history, fig_root / f"clinical_setmae_history_{feature_tag}.png", "Clinical Set-MAE")
            print(f"[clinical-multitask][set-mae] epoch={epoch} train={train_loss:.5f} val={val_loss:.5f} best={best_val:.5f}", flush=True)

    if args.mode == "pretrain":
        return

    if mae_best.exists():
        best_ckpt = torch.load(mae_best, map_location=device)
        encoder.load_state_dict(best_ckpt["encoder"])
        print(f"[clinical-multitask] loaded Set-MAE best encoder: {mae_best}")

    multitask = ClinicalMultiTaskModel(
        encoder,
        n_diseases=len(diseases),
        n_onset_bins=len(bins) - 1,
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    downstream_latest = out_root / "multitask_latest.pt"
    downstream_best = out_root / "multitask_best.pt"
    downstream_history = out_root / "multitask_history.csv"
    start_epoch = 1
    best_score = -float("inf")
    bad_epochs = 0
    min_delta = float(model_cfg.get("early_stop_min_delta", 0.0))
    if args.resume and downstream_latest.exists():
        ckpt = torch.load(downstream_latest, map_location=device)
        multitask.load_state_dict(ckpt["model"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", best_score))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        print(f"[clinical-multitask] resumed downstream from epoch {start_epoch - 1}")

    loaders = {
        "train": make_multitask_loader(preprocessor, train_df, diseases, bins, int(model_cfg["batch_size"]), int(model_cfg["num_workers"]), True),
        "val": make_multitask_loader(preprocessor, val_df, diseases, bins, int(model_cfg["batch_size"]), int(model_cfg["num_workers"]), False),
        "test": make_multitask_loader(preprocessor, test_df, diseases, bins, int(model_cfg["batch_size"]), int(model_cfg["num_workers"]), False),
    }
    optimizer = torch.optim.AdamW(multitask.parameters(), lr=float(model_cfg["learning_rate"]), weight_decay=float(model_cfg["weight_decay"]))
    if args.resume and downstream_latest.exists() and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    weights = pos_weights_from_df(train_df, diseases)
    weights = {k: v.to(device) for k, v in weights.items()}
    lambdas = model_cfg.get("multitask_loss_weights", {"prevalent": 1.0, "incident": 1.0, "onset": 0.5})

    for epoch in range(start_epoch, int(model_cfg["finetune_epochs"]) + 1):
        train_loss, parts = train_multitask_epoch(
            multitask, loaders["train"], optimizer, device, weights, lambdas, f"multitask train {epoch}"
        )
        val_metrics, _ = evaluate_multitask(multitask, loaders["val"], device, diseases)
        score_keys = [f"{d}_incident_auroc" for d in diseases]
        score = float(np.nanmean([val_metrics[k] for k in score_keys]))
        row = {"epoch": epoch, "train_loss": train_loss, **parts, **{f"val_{k}": v for k, v in val_metrics.items()}}
        append_history(downstream_history, row)
        improved = score > best_score + min_delta
        if improved:
            best_score = score
            bad_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model": multitask.state_dict(),
                    "encoder": encoder.state_dict(),
                    "features": preprocessor.feature_columns,
                    "diseases": diseases,
                    "onset_bins": bins,
                    "best_score": best_score,
                },
                downstream_best,
            )
        else:
            bad_epochs += 1
        torch.save(
            {
                "epoch": epoch,
                "model": multitask.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_score": best_score,
                "bad_epochs": bad_epochs,
            },
            downstream_latest,
        )
        plot_history(downstream_history, fig_root / f"clinical_multitask_history_{feature_tag}.png", "Clinical Multitask")
        print(
            f"[clinical-multitask][downstream] epoch={epoch} train={train_loss:.5f} "
            f"val_mean_incident_auroc={score:.5f} best={best_score:.5f} "
            f"bad_epochs={bad_epochs}/{int(model_cfg['patience'])}",
            flush=True,
        )
        if bad_epochs >= int(model_cfg["patience"]):
            print(f"[clinical-multitask][downstream] early stopping at epoch {epoch}", flush=True)
            break

    multitask.load_state_dict(torch.load(downstream_best, map_location=device)["model"])
    all_metrics = {}
    pred_frames = []
    for split, loader, split_df in [("train", loaders["train"], train_df), ("val", loaders["val"], val_df), ("test", loaders["test"], test_df)]:
        metrics, pred = evaluate_multitask(multitask, loader, device, diseases)
        all_metrics[split] = metrics
        frame = pd.DataFrame({"eid": split_df["eid"].to_numpy(), "split": split})
        for j, disease in enumerate(diseases):
            frame[f"{disease}_prevalent_score"] = pred["prevalent"][:, j]
            frame[f"{disease}_incident_score"] = pred["incident"][:, j]
            frame[f"{disease}_prevalent_label"] = pred["prevalent_y"][:, j].astype(int)
            frame[f"{disease}_incident_label"] = pred["incident_y"][:, j].astype(int)
            frame[f"{disease}_onset_label"] = pred["onset_y"][:, j].astype(int)
            frame[f"{disease}_onset_pred_bin"] = pred["onset"][:, j, :].argmax(axis=1)
        pred_frames.append(frame)

    save_json(metric_root / f"clinical_setmae_multitask_{feature_tag}_metrics.json", all_metrics)
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_root / f"clinical_setmae_multitask_{feature_tag}_predictions.csv", index=False)
    save_json(out_root / "run_config.json", {"diseases": diseases, "onset_bins": bins, "features": preprocessor.feature_columns})
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[clinical-multitask] saved best model: {downstream_best}")


if __name__ == "__main__":
    main()
