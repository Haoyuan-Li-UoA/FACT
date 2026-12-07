#!/usr/bin/env python3
"""Train ECG-only heads on cached full PULSE patch embeddings."""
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
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.config import load_config, resolve_path  # noqa: E402
from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402


def finite_bins(raw: list) -> list[float]:
    out = [float("inf") if str(x).lower() in {"inf", "infinity"} else float(x) for x in raw]
    if not math.isinf(out[-1]):
        out.append(float("inf"))
    return out


def get_device(name: str) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class PulseEmbeddingDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cls: np.ndarray,
        patches: np.ndarray,
        diseases: list[str],
        bins: list[float],
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.cls = cls
        self.patches = patches
        self.diseases = diseases
        self.bins = bins
        self._make_targets()

    def _make_targets(self) -> None:
        n, d = len(self.df), len(self.diseases)
        cutoffs = np.asarray(self.bins[1:], dtype=np.float32)
        self.prevalent = np.zeros((n, d), dtype=np.float32)
        self.incident = np.zeros((n, d), dtype=np.float32)
        self.incident_mask = np.ones((n, d), dtype=np.float32)
        self.onset = np.full((n, d), -100, dtype=np.int64)
        for j, disease in enumerate(self.diseases):
            y = pd.to_numeric(self.df.get(f"years_to_{disease}", np.nan), errors="coerce").to_numpy(np.float32)
            prev = np.isfinite(y) & (y <= 0)
            inc = np.isfinite(y) & (y > 0)
            self.prevalent[:, j] = prev.astype(np.float32)
            self.incident[:, j] = inc.astype(np.float32)
            self.incident_mask[:, j] = (~prev).astype(np.float32)
            self.onset[inc, j] = np.searchsorted(cutoffs, y[inc]).astype(np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row_idx = int(self.df.iloc[idx]["row_idx"])
        targets = {
            "prevalent": torch.as_tensor(self.prevalent[idx], dtype=torch.float32),
            "incident": torch.as_tensor(self.incident[idx], dtype=torch.float32),
            "incident_mask": torch.as_tensor(self.incident_mask[idx], dtype=torch.float32),
            "onset": torch.as_tensor(self.onset[idx], dtype=torch.long),
        }
        return (
            torch.as_tensor(self.cls[row_idx], dtype=torch.float32),
            torch.as_tensor(self.patches[row_idx], dtype=torch.float32),
            targets,
            int(self.df.iloc[idx]["eid"]),
        )


def make_weighted_sampler(df: pd.DataFrame, target_pos_frac: float) -> WeightedRandomSampler:
    labels = df["is_positive_task_sample"].fillna(0).astype(int).to_numpy()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Cannot build sampler: n_pos={n_pos}, n_neg={n_neg}")
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def pos_weights_uniform(diseases: list[str]) -> dict[str, torch.Tensor]:
    n_d = len(diseases)
    return {"prevalent": torch.ones(n_d), "incident": torch.ones(n_d)}


def hard_negative_ranking_loss(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None,
    margin: float, hard_frac: float,
) -> torch.Tensor:
    """Pairwise hinge ranking loss (per disease column), restricted to the
    hardest negatives per positive (those already scoring close to or above
    the positive). Unlike BCE, this directly penalizes exactly the failure
    mode that hurts top-k% capture: a negative outranking a positive."""
    if mask is not None:
        valid = mask.bool()
        logits = logits[valid]
        targets = targets[valid]
    pos = logits[targets == 1]
    neg = logits[targets == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0
    diff = neg.unsqueeze(0) - pos.unsqueeze(1)  # (n_pos, n_neg) = neg_logit - pos_logit
    hinge = torch.clamp(margin + diff, min=0.0)
    if 0.0 < hard_frac < 1.0:
        k = max(1, int(round(hard_frac * neg.numel())))
        hinge, _ = torch.topk(hinge, k=k, dim=1)
    return hinge.mean()


def multitask_loss(outputs, targets, pos_weights, lambdas, rank_cfg=None):
    prev = targets["prevalent"]
    inc = targets["incident"]
    inc_mask = targets["incident_mask"]
    onset = targets["onset"]
    bce_prev = nn.functional.binary_cross_entropy_with_logits(
        outputs["prevalent_logits"], prev, pos_weight=pos_weights["prevalent"].to(prev.device)
    )
    raw_inc = nn.functional.binary_cross_entropy_with_logits(
        outputs["incident_logits"], inc, pos_weight=pos_weights["incident"].to(inc.device), reduction="none"
    )
    bce_inc = (raw_inc * inc_mask).sum() / inc_mask.sum().clamp_min(1.0)
    onset_losses = []
    for j in range(outputs["onset_logits"].shape[1]):
        valid = onset[:, j] >= 0
        if valid.any():
            onset_losses.append(nn.functional.cross_entropy(outputs["onset_logits"][valid, j, :], onset[valid, j]))
    ce_onset = torch.stack(onset_losses).mean() if onset_losses else outputs["incident_logits"].sum() * 0.0
    total = float(lambdas["prevalent"]) * bce_prev + float(lambdas["incident"]) * bce_inc + float(lambdas["onset"]) * ce_onset

    rank_loss_value = 0.0
    if rank_cfg is not None and float(rank_cfg["weight"]) > 0.0:
        n_d = outputs["prevalent_logits"].shape[1]
        rank_terms = []
        for j in range(n_d):
            rank_terms.append(
                hard_negative_ranking_loss(
                    outputs["prevalent_logits"][:, j], prev[:, j], None,
                    margin=rank_cfg["margin"], hard_frac=rank_cfg["hard_frac"],
                )
            )
            rank_terms.append(
                hard_negative_ranking_loss(
                    outputs["incident_logits"][:, j], inc[:, j], inc_mask[:, j],
                    margin=rank_cfg["margin"], hard_frac=rank_cfg["hard_frac"],
                )
            )
        rank_loss = torch.stack(rank_terms).mean()
        total = total + float(rank_cfg["weight"]) * rank_loss
        rank_loss_value = float(rank_loss.detach())

    return total, {
        "prev_loss": float(bce_prev.detach()),
        "inc_loss": float(bce_inc.detach()),
        "onset_loss": float(ce_onset.detach()),
        "rank_loss": rank_loss_value,
    }


def safe_auc(y, p, kind="roc"):
    if len(np.unique(y.astype(int))) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def capture_at_budget(y: np.ndarray, score: np.ndarray, budget: float) -> tuple[int, float]:
    if len(y) == 0 or y.sum() == 0:
        return 0, float("nan")
    k = max(1, int(round(len(y) * budget)))
    order = np.argsort(-score)
    top = y[order[:k]]
    captured = int(top.sum())
    return captured, captured / float(y.sum())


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
        for budget in (0.01, 0.05, 0.10):
            captured, sens = capture_at_budget(prev_y, eid_prev_score[:, j], budget)
            metrics[f"{disease}_prevalent_top{int(budget * 100)}pct_captured"] = captured
            metrics[f"{disease}_prevalent_top{int(budget * 100)}pct_sensitivity"] = sens
    return metrics


def train_epoch(model, loader, optimizer, device, pos_weights, lambdas, desc, rank_cfg=None):
    model.train()
    losses, parts_list = [], []
    for cls, patches, targets, _ in tqdm(loader, desc=desc, leave=False):
        cls = cls.to(device)
        patches = patches.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        outputs = model(cls, patches)
        loss, parts = multitask_loss(outputs, targets, pos_weights, lambdas, rank_cfg=rank_cfg)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        parts_list.append(parts)
    mean_parts = {k: float(np.mean([p[k] for p in parts_list])) for k in parts_list[0]} if parts_list else {}
    return float(np.mean(losses)) if losses else float("nan"), mean_parts


@torch.no_grad()
def predict_epoch(model, loader, device):
    model.eval()
    all_eids, prev_scores, inc_scores, onset_scores = [], [], [], []
    prev_labels, inc_labels, inc_masks, onset_labels = [], [], [], []
    for cls, patches, targets, eids in tqdm(loader, desc="predict", leave=False):
        outputs = model(cls.to(device), patches.to(device))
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN+MLP head on cached PULSE patch embeddings.")
    parser.add_argument("--config", default="modeling/configs/lowq_residual_fusion.yaml")
    parser.add_argument("--feature-dir", default="modeling/outputs/features/pulse_patch_lowq")
    parser.add_argument("--feature-tag", default="pulse_patch_cnn6_lowq")
    parser.add_argument("--head-type", choices=["attention", "cnn", "multiscale", "transformer", "lead"], default="cnn")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cnn-channels", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=6)
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--n-queries", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--no-cls", action="store_true", help="Do not concatenate the frozen PULSE CLS vector into the patch head.")
    parser.add_argument("--train-pos-frac", type=float, default=0.30)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--ranking-loss-weight", type=float, default=0.0,
        help="Weight of an auxiliary pairwise hard-negative ranking loss added to the BCE multitask "
        "loss. 0.0 (default) reproduces the original BCE-only objective exactly.",
    )
    parser.add_argument("--ranking-margin", type=float, default=1.0)
    parser.add_argument(
        "--ranking-hard-frac", type=float, default=1.0,
        help="Fraction of the hardest (highest-scoring) negatives per positive kept in the ranking "
        "loss each batch. 1.0 uses all negatives; smaller values concentrate the loss on the "
        "negatives currently crowding the top of the ranked list.",
    )
    parser.add_argument(
        "--capture-target", default=None,
        help="Disease name (e.g. IHD) to additionally select a checkpoint for by validation top-5%% "
        "capture, subject to an AUROC floor. If unset, only the original mean-AUROC checkpoint "
        "(best.pt) is produced.",
    )
    parser.add_argument("--capture-budget", type=float, default=0.05)
    parser.add_argument(
        "--capture-auroc-tolerance", type=float, default=0.005,
        help="The capture-selected checkpoint must have val mean-AUROC within this margin of the "
        "best mean-AUROC observed so far in the run.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    feature_dir = resolve_path(project_root, args.feature_dir)
    diseases = list(cfg["task"]["diseases"])
    ecg_cfg = cfg.get("ecg_model", {})
    bins = finite_bins(ecg_cfg.get("onset_bins", cfg["clinical_model"].get("onset_bins", [0, 1, 3, 5, 10, "inf"])))
    lambdas = ecg_cfg.get("multitask_loss_weights", {"prevalent": 1.0, "incident": 1.0, "onset": 0.5})

    seed_everything(int(cfg["split"]["seed"]))
    device = get_device(args.device)
    meta = pd.read_csv(feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    print(f"[patch-head] feature_dir={feature_dir} rows={len(meta)} eids={meta.eid.nunique()}")
    print(f"[patch-head] splits={meta['split'].value_counts().to_dict()}")
    if args.dry_run:
        return

    cls = np.load(feature_dir / "cls.npy", mmap_mode="r")
    patches = np.load(feature_dir / "patches.npy", mmap_mode="r")
    train_df = meta[meta["split"] == "train"].copy()
    val_df = meta[meta["split"] == "val"].copy()
    test_df = meta[meta["split"] == "test"].copy()

    def make_loader(split_df: pd.DataFrame, is_train: bool):
        ds = PulseEmbeddingDataset(split_df, cls, patches, diseases, bins)
        if is_train and args.train_pos_frac > 0:
            return DataLoader(
                ds,
                batch_size=args.batch_size,
                sampler=make_weighted_sampler(split_df, args.train_pos_frac),
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
            )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=is_train, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    train_loader = make_loader(train_df, True)
    val_loader = make_loader(val_df, False)
    test_loader = make_loader(test_df, False)

    model = build_patch_head(
        args.head_type,
        cnn_channels=args.cnn_channels,
        n_conv_layers=args.conv_layers,
        mlp_hidden=args.mlp_hidden,
        n_diseases=len(diseases),
        n_onset_bins=len(bins) - 1,
        dropout=args.dropout,
        use_cls=not args.no_cls,
        n_queries=args.n_queries,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    pos_weights = pos_weights_uniform(diseases)
    rank_cfg = {"weight": args.ranking_loss_weight, "margin": args.ranking_margin, "hard_frac": args.ranking_hard_frac}

    out_root = resolve_path(project_root, cfg["outputs"]["model_dir"]) / f"ecg_patch_head_{args.feature_tag}"
    metric_root = resolve_path(project_root, cfg["outputs"]["metric_dir"])
    pred_root = resolve_path(project_root, cfg["outputs"]["prediction_dir"])
    for p in [out_root, metric_root, pred_root]:
        p.mkdir(parents=True, exist_ok=True)
    history_path = out_root / "history.csv"
    best_path = out_root / "best.pt"
    latest_path = out_root / "latest.pt"
    best_capture_path = out_root / "best_capture.pt"

    def checkpoint_payload(epoch: int, best_score_value: float) -> dict:
        return {
            "epoch": epoch,
            "model": model.state_dict(),
            "best_score": best_score_value,
            "diseases": diseases,
            "onset_bins": bins,
            "head_type": args.head_type,
            "cnn_channels": args.cnn_channels,
            "conv_layers": args.conv_layers,
            "mlp_hidden": args.mlp_hidden,
            "dropout": args.dropout,
            "n_queries": args.n_queries,
            "transformer_layers": args.transformer_layers,
            "transformer_heads": args.transformer_heads,
            "use_cls": not args.no_cls,
        }

    best_score = -float("inf")
    bad_epochs = 0
    start_epoch = 1
    best_auroc_mean_ever = -float("inf")
    best_capture_score = -float("inf")
    capture_key = f"{args.capture_target}_prevalent_top{int(args.capture_budget * 100)}pct_sensitivity" if args.capture_target else None
    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", best_score))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        print(f"[patch-head] resumed from epoch {start_epoch - 1}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, parts = train_epoch(
            model, train_loader, optimizer, device, pos_weights, lambdas, f"patch-cnn train {epoch}", rank_cfg=rank_cfg
        )
        val_pred = predict_epoch(model, val_loader, device)
        val_metrics = evaluate_eid_level(val_pred, diseases)
        score_keys = [f"{d}_{task}_auroc" for d in diseases for task in ["prevalent", "incident"]]
        score = float(np.nanmean([val_metrics.get(k, 0.5) for k in score_keys]))
        append_csv(history_path, {"epoch": epoch, "train_loss": train_loss, **parts, **{f"val_{k}": v for k, v in val_metrics.items()}})
        best_auroc_mean_ever = max(best_auroc_mean_ever, score)
        improved = score > best_score + 5e-4
        if improved:
            best_score = score
            bad_epochs = 0
            torch.save(checkpoint_payload(epoch, best_score), best_path)
        else:
            bad_epochs += 1
        # Separate, capture-oriented checkpoint: only ever considered among epochs whose
        # mean-AUROC is within tolerance of the best mean-AUROC seen so far in this run, so it
        # cannot trade away overall discrimination for a noisy top-k spike.
        capture_note = ""
        if capture_key is not None:
            capture_val = val_metrics.get(capture_key, float("nan"))
            auroc_ok = score >= best_auroc_mean_ever - args.capture_auroc_tolerance
            if auroc_ok and np.isfinite(capture_val) and capture_val > best_capture_score:
                best_capture_score = capture_val
                torch.save(checkpoint_payload(epoch, score), best_capture_path)
                capture_note = f" capture[{args.capture_target}]={capture_val:.4f}(saved)"
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_score": best_score, "bad_epochs": bad_epochs}, latest_path)
        print(
            f"[patch-head][epoch {epoch}] loss={train_loss:.4f} "
            + " ".join(f"{d}_inc={val_metrics.get(f'{d}_incident_auroc', float('nan')):.4f}" for d in diseases)
            + f" mean4={score:.4f} best={best_score:.4f} bad={bad_epochs}/{args.patience}{capture_note}",
            flush=True,
        )
        if bad_epochs >= args.patience:
            print(f"[patch-head] early stopping at epoch {epoch}")
            break

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"[patch-head] loaded best epoch {ckpt['epoch']}")

    all_metrics, pred_frames = {}, []
    for split, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        pred = predict_epoch(model, loader, device)
        all_metrics[split] = evaluate_eid_level(pred, diseases)
        rows = []
        for eid in np.unique(pred["eid"]):
            mask = pred["eid"] == eid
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

    save_json(metric_root / f"ecg_patch_head_{args.feature_tag}_metrics.json", all_metrics)
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_root / f"ecg_patch_head_{args.feature_tag}_predictions.csv", index=False)
    print("[patch-head] test metrics:")
    print(json.dumps(all_metrics["test"], indent=2))
    print(f"[patch-head] saved {out_root}")


if __name__ == "__main__":
    main()
