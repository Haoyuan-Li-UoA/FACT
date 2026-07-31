#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-Clinical" (training procedure for the
#                 architecture defined in clinical_setmae.py: Set-MAE
#                 self-supervised pretraining, then supervised fine-tuning of
#                 g_clin^s per task/disease).
# Produces      : the frozen Clinical-only checkpoint reused, unchanged, for
#                 both UKB development (Table 1 "FACT-Clinical" row, Table 3
#                 AF Clinical columns) and external community frozen external inference
#                 (Table 1 external community Clinical columns, RQ2).
# Checklist ref : 4.7 (seeding), 4.13 (final hyperparameters: batch_size=512,
#                 lr=3e-4, weight_decay=1e-4, mask_ratio=0.35, pretrain
#                 epochs<=20, finetune epochs<=30, patience=6).
# =============================================================================
"""Clinical-only Set-MAE + missing-aware feature-token baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.config import load_config, resolve_path
from modeling.ecdd.features import TaskSpec, clinical_feature_columns, task_frame
from modeling.ecdd.clinical_setmae import (
    ClinicalArrayDataset,
    ClinicalClassifier,
    ClinicalPreprocessor,
    ClinicalSetMAE,
    MissingAwareFeatureEncoder,
)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_loaders(
    preprocessor: ClinicalPreprocessor,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_x, train_m = preprocessor.transform(train_df)
    val_x, val_m = preprocessor.transform(val_df)
    test_x, test_m = preprocessor.transform(test_df)
    train_y = train_df[label_col].to_numpy(dtype=np.float32)
    val_y = val_df[label_col].to_numpy(dtype=np.float32)
    test_y = test_df[label_col].to_numpy(dtype=np.float32)
    train_loader = DataLoader(
        ClinicalArrayDataset(train_x, train_m, train_y),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        ClinicalArrayDataset(val_x, val_m, val_y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        ClinicalArrayDataset(test_x, test_m, test_y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


def make_mae_loaders(
    preprocessor: ClinicalPreprocessor,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    train_x, train_m = preprocessor.transform(train_df)
    val_x, val_m = preprocessor.transform(val_df)
    train_loader = DataLoader(
        ClinicalArrayDataset(train_x, train_m),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        ClinicalArrayDataset(val_x, val_m),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def build_encoder(n_features: int, model_cfg: dict) -> MissingAwareFeatureEncoder:
    return MissingAwareFeatureEncoder(
        n_features=n_features,
        d_model=int(model_cfg["d_model"]),
        n_heads=int(model_cfg["n_heads"]),
        n_layers=int(model_cfg["n_layers"]),
        dropout=float(model_cfg["dropout"]),
    )


def mae_epoch(model: ClinicalSetMAE, loader: DataLoader, optimizer, device: torch.device) -> float:
    model.train(optimizer is not None)
    losses: list[float] = []
    for values, observed in loader:
        values = values.to(device)
        observed = observed.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        recon, mae_mask = model(values, observed)
        denom = mae_mask.sum().clamp_min(1.0)
        loss = (((recon - values) ** 2) * mae_mask).sum() / denom
        if optimizer is not None:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict_classifier(model: ClinicalClassifier, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for values, observed, y in loader:
        logits = model(values.to(device), observed.to(device))
        scores.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(scores)


def classification_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    if len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
        out["auprc"] = float(average_precision_score(y_true, y_score))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    pred = (y_score >= 0.5).astype(int)
    out["accuracy"] = float((pred == y_true).mean())
    out["positive_rate"] = float(y_true.mean())
    out["predicted_positive_rate"] = float(pred.mean())
    return out


def train_classifier_epoch(
    model: ClinicalClassifier,
    loader: DataLoader,
    optimizer,
    loss_fn,
    device: torch.device,
) -> float:
    model.train()
    losses: list[float] = []
    for values, observed, y in loader:
        values = values.to(device)
        observed = observed.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(values, observed)
        loss = loss_fn(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train clinical-only baselines.")
    parser.add_argument("--config", default="modeling/configs/default.yaml")
    parser.add_argument("--disease", default="AF", choices=["AF", "IHD"])
    parser.add_argument("--mode", default="all", choices=["pretrain", "finetune", "all"])
    parser.add_argument("--pretrained", default="", help="Optional Set-MAE checkpoint for finetune mode.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest, labels, and features without training.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    model_cfg = cfg["clinical_model"]
    seed_everything(int(cfg["split"]["seed"]))
    device = get_device(args.device)

    manifest_path = resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "clinical_full_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}. Run modeling/run_modeling.py --steps manifests first.")

    df = pd.read_csv(manifest_path, low_memory=False)
    task = TaskSpec(disease=args.disease, horizon_years=int(cfg["task"]["horizon_years"]))
    df = task_frame(df, task, strict_eligible=bool(cfg["task"].get("strict_incident", True)))
    features = clinical_feature_columns(df, diseases=cfg["task"]["diseases"])
    split_counts = df["split"].value_counts().to_dict()
    positives = df.groupby("split")[task.label_col].sum().to_dict()
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    print(f"[clinical] manifest={manifest_path}")
    print(f"[clinical] task={task.label_col}")
    print("[clinical] model=set_mae_missing_aware_feature_transformer")
    print(f"[clinical] mode={args.mode} device={device}")
    print(f"[clinical] rows={len(df)} features={len(features)}")
    print(f"[clinical] split_counts={split_counts}")
    print(f"[clinical] positives_by_split={positives}")

    if args.dry_run:
        return

    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / f"clinical_setmae_{args.disease}_{task.horizon_years}y"
    metric_root = resolve_path(project_root, cfg["outputs"]["metric_dir"])
    pred_root = resolve_path(project_root, cfg["outputs"]["prediction_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    metric_root.mkdir(parents=True, exist_ok=True)
    pred_root.mkdir(parents=True, exist_ok=True)

    preprocessor = ClinicalPreprocessor.fit(train_df, features)
    preprocessor_path = out_root / "preprocessor.json"
    preprocessor.save(preprocessor_path)

    encoder = build_encoder(len(features), model_cfg).to(device)
    mae_ckpt_path = out_root / "setmae_encoder.pt"

    if args.mode in {"pretrain", "all"}:
        mae_model = ClinicalSetMAE(encoder, mask_ratio=float(model_cfg["mask_ratio"])).to(device)
        train_mae_loader, val_mae_loader = make_mae_loaders(
            preprocessor,
            train_df,
            val_df,
            int(model_cfg["batch_size"]),
            int(model_cfg["num_workers"]),
        )
        optimizer = torch.optim.AdamW(
            mae_model.parameters(),
            lr=float(model_cfg["learning_rate"]),
            weight_decay=float(model_cfg["weight_decay"]),
        )
        best_val = float("inf")
        bad_epochs = 0
        history: list[dict[str, float]] = []
        for epoch in range(1, int(model_cfg["pretrain_epochs"]) + 1):
            train_loss = mae_epoch(mae_model, train_mae_loader, optimizer, device)
            with torch.no_grad():
                val_loss = mae_epoch(mae_model, val_mae_loader, None, device)
            history.append({"epoch": epoch, "train_mae_loss": train_loss, "val_mae_loss": val_loss})
            print(f"[clinical][pretrain] epoch={epoch} train_loss={train_loss:.5f} val_loss={val_loss:.5f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                bad_epochs = 0
                torch.save({"encoder": encoder.state_dict(), "preprocessor": str(preprocessor_path), "features": features}, mae_ckpt_path)
            else:
                bad_epochs += 1
                if bad_epochs >= int(model_cfg["patience"]):
                    break
        (out_root / "setmae_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if args.mode == "pretrain":
        print(f"[clinical] saved Set-MAE encoder: {mae_ckpt_path}")
        return

    load_path = Path(args.pretrained) if args.pretrained else mae_ckpt_path
    if load_path.exists():
        ckpt = torch.load(load_path, map_location=device)
        encoder.load_state_dict(ckpt["encoder"])
        print(f"[clinical] loaded pretrained encoder: {load_path}")
    elif args.mode == "finetune":
        raise FileNotFoundError(f"Missing pretrained checkpoint: {load_path}")

    train_loader, val_loader, test_loader = make_loaders(
        preprocessor,
        train_df,
        val_df,
        test_df,
        task.label_col,
        int(model_cfg["batch_size"]),
        int(model_cfg["num_workers"]),
    )
    classifier = ClinicalClassifier(encoder, dropout=float(model_cfg["dropout"])).to(device)
    pos = float(train_df[task.label_col].sum())
    neg = float(len(train_df) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(model_cfg["learning_rate"]),
        weight_decay=float(model_cfg["weight_decay"]),
    )

    best_val = -float("inf")
    bad_epochs = 0
    best_path = out_root / "classifier.pt"
    history: list[dict[str, float]] = []
    for epoch in range(1, int(model_cfg["finetune_epochs"]) + 1):
        train_loss = train_classifier_epoch(classifier, train_loader, optimizer, loss_fn, device)
        y_val, p_val = predict_classifier(classifier, val_loader, device)
        val_metrics = classification_metrics(y_val, p_val)
        row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(
            f"[clinical][finetune] epoch={epoch} train_loss={train_loss:.5f} "
            f"val_auroc={val_metrics['auroc']:.5f} val_auprc={val_metrics['auprc']:.5f}",
            flush=True,
        )
        score = val_metrics["auroc"]
        if score > best_val:
            best_val = score
            bad_epochs = 0
            torch.save(
                {
                    "model": classifier.state_dict(),
                    "encoder": encoder.state_dict(),
                    "preprocessor": str(preprocessor_path),
                    "features": features,
                    "task": task.label_col,
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= int(model_cfg["patience"]):
                break

    classifier.load_state_dict(torch.load(best_path, map_location=device)["model"])
    metrics: dict[str, dict[str, float]] = {}
    predictions: list[pd.DataFrame] = []
    for split, loader, split_df in [("train", train_loader, train_df), ("val", val_loader, val_df), ("test", test_loader, test_df)]:
        y_true, y_score = predict_classifier(classifier, loader, device)
        metrics[split] = classification_metrics(y_true, y_score)
        predictions.append(
            pd.DataFrame(
                {
                    "eid": split_df["eid"].to_numpy(),
                    "split": split,
                    "disease": args.disease,
                    "label": y_true.astype(int),
                    "score": y_score,
                }
            )
        )

    metric_path = metric_root / f"clinical_setmae_{args.disease}_{task.horizon_years}y_metrics.json"
    pred_path = pred_root / f"clinical_setmae_{args.disease}_{task.horizon_years}y_predictions.csv"
    (out_root / "finetune_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.concat(predictions, ignore_index=True).to_csv(pred_path, index=False)
    print(json.dumps(metrics, indent=2))
    print(f"[clinical] saved model: {best_path}")
    print(f"[clinical] saved metrics: {metric_path}")
    print(f"[clinical] saved predictions: {pred_path}")


if __name__ == "__main__":
    main()
