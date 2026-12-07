#!/usr/bin/env python3
"""Train an ECG-image IHD-death prognosis student with morphology auxiliary supervision.

Story: the CODE-15%->UKB stratified-split image checkpoint
(`code15_ihd_5y_death_stratified_split`, test AUROC 0.746) is already a
strong baseline. This script warm-starts from that checkpoint's encoder +
death head, then adds a second regression branch that predicts a compact set
of clinically interpretable signal-derived morphology features (PR/QRS/QT/RR
duration, rhythm variability, regional ST-T/ischemia summaries, QRS
progression). The goal is (a) any further AUROC lift over 0.746, and (b)
patch-attention maps that are aligned with known ECG morphology -- something
the opaque baseline CNN2 head does not provide.

Requires a PULSE patch cache directory with cls.npy, patches.npy, and
metadata.csv (eid, split, row_idx after reset_index). Build one with
ecg-image-modeling/scripts/extract_pulse_patch_embeddings.py, or point
--feature-dir at a synthetic cache for a smoke test (see --smoke).
"""
from __future__ import annotations

import argparse
import csv
import json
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

from modeling.ecdd.patch_heads import build_patch_head  # noqa: E402

DEFAULT_MORPH_TARGETS = [
    # Global conduction/repolarization duration
    "global_PR_s",
    "global_QRS_s",
    "global_QT_s",
    "global_RR_s",
    "global_QTc_Bazett",
    "global_QTc_Fridericia",
    "global_QTc_Framingham",
    # Rate / rhythm variability
    "rhythm_heart_rate",
    "rhythm_RR_std_ms",
    "rhythm_pNN50",
    "rhythm_af_irregularity",
    # Regional ST-T / ischemia summaries (IHD-relevant)
    "V1_ST80",
    "V5_ST80",
    "anterior_ST80_mean",
    "inferior_ST80_mean",
    "lateral_ST80_mean",
    "precordial_T_area_abs_mean",
    "T_inversion_ratio",
    # QRS amplitude / progression
    "anterior_R_abs_std",
    "precordial_R_progression_slope",
]


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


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
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def jsonable_args(args: argparse.Namespace) -> dict:
    out = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def safe_metric(y, score, kind: str = "roc") -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    return float(average_precision_score(y, score))


def load_task_frame(
    feature_dir: Path,
    labels_path: Path,
    handcrafted_path: Path,
    morph_targets: list[str],
    task: str,
    horizon: int,
    split_override: Path,
    split_override_col: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    meta = pd.read_csv(feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    labels = pd.read_csv(labels_path, low_memory=False)
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce")
    labels["eid"] = pd.to_numeric(labels["eid"], errors="coerce")
    task = task.upper()
    cohort_col = f"{task}_ecg_prognosis_cohort"
    label_col = f"{task}_ecg_prog_death_{horizon}y"
    eligible_col = f"{label_col}_eligible"
    keep = ["eid", cohort_col, label_col, eligible_col]
    df = meta.merge(labels[keep], on="eid", how="inner")
    cohort = pd.to_numeric(df[cohort_col], errors="coerce").fillna(0).astype(int) == 1
    eligible = pd.to_numeric(df[eligible_col], errors="coerce").fillna(0).astype(int) == 1
    df = df[cohort & eligible].copy()
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int)

    override = pd.read_csv(split_override, usecols=["eid", split_override_col], low_memory=False)
    override["eid"] = pd.to_numeric(override["eid"], errors="coerce")
    df = df.merge(override[["eid", split_override_col]], on="eid", how="inner")
    df["split"] = df[split_override_col]
    df = df.drop(columns=[split_override_col])

    hc = pd.read_csv(handcrafted_path, low_memory=False)
    hc["eid"] = pd.to_numeric(hc["eid"], errors="coerce")
    if "instance" in hc.columns:
        hc = hc.sort_values(["eid", "instance"]).drop_duplicates("eid", keep="first")
    else:
        hc = hc.drop_duplicates("eid")
    missing_targets = [c for c in morph_targets if c not in hc.columns]
    if missing_targets:
        raise ValueError(f"Handcrafted feature file missing morphology targets: {missing_targets}")
    df = df.merge(hc[["eid"] + morph_targets], on="eid", how="left")

    train_mask = df["split"] == "train"
    target_arr = df[morph_targets].to_numpy(dtype=np.float64)
    train_vals = target_arr[train_mask.to_numpy()]
    mean = np.nanmean(train_vals, axis=0)
    std = np.nanstd(train_vals, axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    print(f"[morph-targets] n={len(morph_targets)} names={morph_targets}")
    print(f"[morph-targets] train mean={np.round(mean, 3).tolist()}")
    print(f"[morph-targets] train std={np.round(std, 3).tolist()}")

    df = df.reset_index(drop=True)
    return df, mean.astype(np.float32), std.astype(np.float32)


class MorphologyStudentDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        cls: np.ndarray,
        patches: np.ndarray,
        label_col: str,
        morph_targets: list[str],
        morph_mean: np.ndarray,
        morph_std: np.ndarray,
    ) -> None:
        self.df = frame.reset_index(drop=True)
        self.cls = cls
        self.patches = patches
        self.labels = pd.to_numeric(self.df[label_col], errors="coerce").fillna(0).astype(np.float32).to_numpy()
        raw = self.df[morph_targets].to_numpy(dtype=np.float32)
        self.morph_mask = (~np.isnan(raw)).astype(np.float32)
        raw_filled = np.nan_to_num(raw, nan=0.0)
        self.morph_target = ((raw_filled - morph_mean[None, :]) / morph_std[None, :]).astype(np.float32)
        self.morph_target = self.morph_target * self.morph_mask  # zero out masked-out entries

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row_idx = int(self.df.iloc[idx]["row_idx"])
        return (
            torch.as_tensor(np.array(self.cls[row_idx], copy=True), dtype=torch.float32),
            torch.as_tensor(np.array(self.patches[row_idx], copy=True), dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.as_tensor(self.morph_target[idx], dtype=torch.float32),
            torch.as_tensor(self.morph_mask[idx], dtype=torch.float32),
            int(self.df.iloc[idx]["eid"]),
        )


class MorphologyStudentHead(nn.Module):
    """Warm-startable from a BinaryPatchHead checkpoint: keeps the same
    `encoder_head` / `out` (death logit) attribute names so
    `load_state_dict(ckpt, strict=False)` populates both, leaving the new
    `morph_head` randomly initialized."""

    def __init__(self, encoder_head: nn.Module, hidden_dim: int, n_morph: int, dropout: float) -> None:
        super().__init__()
        self.encoder_head = encoder_head
        self.out = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.morph_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_morph),
        )

    def encode(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.encoder_head.encode(cls, patches)

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(cls, patches)
        return self.out(h).squeeze(-1), self.morph_head(h)

    @torch.no_grad()
    def attention_map(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        """Recompute the CNN patch head's attention-pool weights over the
        14x14 patch grid for interpretability. Only valid for head_type=cnn
        (PulsePatchCNNMultiTaskHead)."""
        enc = self.encoder_head
        bsz = patches.shape[0]
        side = int(patches.shape[1] ** 0.5)
        x = enc.patch_proj(patches)
        x2d = x.transpose(1, 2).reshape(bsz, -1, side, side)
        x2d = enc.cnn(x2d)
        tokens = x2d.flatten(2).transpose(1, 2)
        attn = torch.softmax(enc.attn_pool(tokens).squeeze(-1), dim=1)
        return attn.view(bsz, side, side)


def build_head(args, n_morph: int) -> MorphologyStudentHead:
    base = build_patch_head(
        args.head_type,
        cnn_channels=args.cnn_channels,
        n_conv_layers=args.conv_layers,
        mlp_hidden=args.mlp_hidden,
        n_diseases=1,
        n_onset_bins=2,
        dropout=args.dropout,
        use_cls=not args.no_cls,
        n_queries=args.n_queries,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
    )
    return MorphologyStudentHead(base, hidden_dim=args.mlp_hidden, n_morph=n_morph, dropout=args.dropout)


def make_sampler(frame: pd.DataFrame, label_col: str, target_pos_frac: float) -> WeightedRandomSampler | None:
    y = pd.to_numeric(frame[label_col], errors="coerce").fillna(0).astype(int).to_numpy()
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if target_pos_frac <= 0 or n_pos == 0 or n_neg == 0:
        return None
    w_pos = float(target_pos_frac / (1.0 - target_pos_frac)) * float(n_neg / n_pos)
    weights = np.where(y == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def make_loader(ds, batch_size, num_workers, device, sampler=None, shuffle=False):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def aggregate_and_score(rows: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = rows.groupby("eid", as_index=False).agg(label=("label", "max"), score=("score", "mean"), image_rows=("score", "size"))
    y = agg["label"].to_numpy(int)
    s = agg["score"].to_numpy(float)
    metrics = {
        "auroc": safe_metric(y, s, "roc"),
        "auprc": safe_metric(y, s, "pr"),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "n_eids": int(len(agg)),
        "positives": int(np.sum(y)) if len(y) else 0,
        "image_rows": int(len(rows)),
    }
    return metrics, agg


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    se = (pred - target) ** 2 * mask
    return se.sum() / mask.sum().clamp_min(1.0)


def train_epoch(model, loader, optimizer, scaler, device, pos_weight, lambda_morph, use_amp) -> tuple[float, float, float]:
    model.train()
    death_losses, morph_losses, total_losses = [], [], []
    for cls, patches, y, morph_y, morph_mask, _ in tqdm(loader, desc="train", leave=False):
        cls = cls.to(device, non_blocking=True)
        patches = patches.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        morph_y = morph_y.to(device, non_blocking=True)
        morph_mask = morph_mask.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            death_logit, morph_pred = model(cls, patches)
            death_loss = nn.functional.binary_cross_entropy_with_logits(death_logit, y, pos_weight=pos_weight)
            morph_loss = masked_mse(morph_pred, morph_y, morph_mask)
            loss = death_loss + lambda_morph * morph_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        death_losses.append(float(death_loss.detach()))
        morph_losses.append(float(morph_loss.detach()))
        total_losses.append(float(loss.detach()))
    return (
        float(np.mean(total_losses)) if total_losses else float("nan"),
        float(np.mean(death_losses)) if death_losses else float("nan"),
        float(np.mean(morph_losses)) if morph_losses else float("nan"),
    )


@torch.no_grad()
def predict(model, loader, device, use_amp) -> pd.DataFrame:
    model.eval()
    rows = []
    for cls, patches, y, _morph_y, _morph_mask, eids in tqdm(loader, desc="predict", leave=False):
        cls = cls.to(device, non_blocking=True)
        patches = patches.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            death_logit, _ = model(cls, patches)
            score = torch.sigmoid(death_logit).float().cpu().numpy()
        for eid, yy, ss in zip(eids.tolist(), y.numpy(), score):
            rows.append({"eid": int(eid), "label": int(yy), "score": float(ss)})
    return pd.DataFrame(rows)


@torch.no_grad()
def dump_attention(model, frame: pd.DataFrame, cls_arr, patches_arr, device, out_path: Path, top_k: int = 40) -> None:
    """Save patch attention maps for the top-scored test eids, for later
    qualitative morphology-alignment figures."""
    model.eval()
    eids, attn_maps, scores, labels = [], [], [], []
    row_idx = frame["row_idx"].to_numpy()
    batch = 64
    for start in range(0, len(frame), batch):
        chunk = frame.iloc[start:start + batch]
        idx = chunk["row_idx"].to_numpy()
        cls_t = torch.as_tensor(np.array(cls_arr[idx]), dtype=torch.float32, device=device)
        patch_t = torch.as_tensor(np.array(patches_arr[idx]), dtype=torch.float32, device=device)
        death_logit, _ = model(cls_t, patch_t)
        attn = model.attention_map(cls_t, patch_t)
        score = torch.sigmoid(death_logit).cpu().numpy()
        eids.extend(chunk["eid"].tolist())
        scores.extend(score.tolist())
        attn_maps.append(attn.cpu().numpy())
    attn_maps = np.concatenate(attn_maps, axis=0)
    order = np.argsort(scores)[::-1][:top_k]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        eid=np.asarray(eids)[order],
        score=np.asarray(scores)[order],
        attention=attn_maps[order],
    )
    print(f"[attn-dump] saved top-{len(order)} attention maps to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="best.pt from code15_ihd_5y_death_stratified_split to warm-start encoder_head+out")
    parser.add_argument("--labels", type=Path, default=ROOT / "ukb_all/ecg_af_ihd_prognosis_labels.csv")
    parser.add_argument("--handcrafted-features", type=Path,
                        default=ROOT / "ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv")
    parser.add_argument("--split-override", type=Path, default=ROOT / "ukb_all/ihd_prognosis_stratified_split.csv")
    parser.add_argument("--split-override-col", default="ihd_prognosis_split")
    parser.add_argument("--task", default="IHD")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--morph-targets", nargs="+", default=None, help="Override the default 19-feature morphology target list")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-root", type=Path, default=ROOT / "ecg-af-prognosis-AAAI-2027/experiments/models")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--head-type", choices=["attention", "cnn", "multiscale", "transformer", "lead"], default="cnn")
    parser.add_argument("--cnn-channels", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=2)
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--n-queries", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--no-cls", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--lambda-morph", type=float, default=0.3)
    parser.add_argument("--train-pos-frac", type=float, default=0.25)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--selection-metric", choices=["auprc", "auroc"], default="auroc")
    parser.add_argument("--attn-dump-top-k", type=int, default=40)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    morph_targets = args.morph_targets or DEFAULT_MORPH_TARGETS
    label_col = f"{args.task.upper()}_ecg_prog_death_{args.horizon}y"

    df, morph_mean, morph_std = load_task_frame(
        args.feature_dir, args.labels, args.handcrafted_features, morph_targets,
        args.task, args.horizon, args.split_override, args.split_override_col,
    )
    cls_arr = np.load(args.feature_dir / "cls.npy", mmap_mode="r")
    patches_arr = np.load(args.feature_dir / "patches.npy", mmap_mode="r")

    out_dir = args.out_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config.json", {**jsonable_args(args), "morph_targets": morph_targets,
                                         "morph_mean": morph_mean.tolist(), "morph_std": morph_std.tolist()})

    frames = {split: df[df["split"] == split].copy().reset_index(drop=True) for split in ["train", "val", "test"]}
    for split, frame in frames.items():
        eid_frame = frame.drop_duplicates("eid")
        print(f"[student] {split}: rows={len(frame)} eids={eid_frame['eid'].nunique()} positives={int(eid_frame[label_col].sum())}")

    datasets = {
        split: MorphologyStudentDataset(frame, cls_arr, patches_arr, label_col, morph_targets, morph_mean, morph_std)
        for split, frame in frames.items()
    }
    sampler = make_sampler(frames["train"], label_col, args.train_pos_frac)
    if sampler is not None:
        pos_weight = torch.tensor(1.0, device=device)
    else:
        y_train = frames["train"].drop_duplicates("eid")[label_col].astype(int)
        n_pos, n_neg = int(y_train.sum()), int((y_train == 0).sum())
        pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32)

    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, args.num_workers, device, sampler=sampler),
        "val": make_loader(datasets["val"], args.batch_size, args.num_workers, device),
        "test": make_loader(datasets["test"], args.batch_size, args.num_workers, device),
    }

    model = build_head(args, n_morph=len(morph_targets)).to(device)
    if args.init_checkpoint is not None:
        ckpt = torch.load(args.init_checkpoint, map_location=device)
        state = ckpt["patch_head"] if "patch_head" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[student] warm-started from {args.init_checkpoint}")
        print(f"[student] missing keys (expected: morph_head.*): {[m for m in missing if not m.startswith('morph_head')]}")
        print(f"[student] unexpected keys: {unexpected}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history_path = out_dir / "history.csv"
    best_path = out_dir / "best.pt"
    best_score = -float("inf")
    bad = 0

    for epoch in range(1, args.epochs + 1):
        total_loss, death_loss, morph_loss = train_epoch(model, loaders["train"], optimizer, scaler, device, pos_weight, args.lambda_morph, use_amp)
        val_pred = predict(model, loaders["val"], device, use_amp)
        val_metrics, _ = aggregate_and_score(val_pred)
        score = val_metrics[args.selection_metric]
        row = {"epoch": epoch, "total_loss": total_loss, "death_loss": death_loss, "morph_loss": morph_loss,
               **{f"val_{k}": v for k, v in val_metrics.items()}}
        append_csv(history_path, row)
        improved = np.isfinite(score) and score > best_score + args.min_delta
        if improved:
            best_score = score
            bad = 0
            torch.save({"epoch": epoch, "patch_head": model.state_dict(), "args": jsonable_args(args),
                        "morph_targets": morph_targets, "val_metrics": val_metrics}, best_path)
        else:
            bad += 1
        print(f"[student] epoch={epoch} total_loss={total_loss:.4f} death_loss={death_loss:.4f} morph_loss={morph_loss:.4f} "
              f"val_auroc={val_metrics['auroc']:.4f} val_auprc={val_metrics['auprc']:.4f} "
              f"best_{args.selection_metric}={best_score:.4f} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["patch_head"])
    print(f"[student] loaded best epoch={ckpt.get('epoch')}")

    metrics = {}
    preds = []
    for split in ["train", "val", "test"]:
        pred_img = predict(model, loaders[split], device, use_amp)
        split_metrics, pred_eid = aggregate_and_score(pred_img)
        pred_eid["split"] = split
        metrics[split] = split_metrics
        preds.append(pred_eid)
    save_json(out_dir / "metrics.json", metrics)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps(metrics["test"], indent=2))

    dump_attention(model, frames["test"], cls_arr, patches_arr, device, out_dir / "test_attention_top.npz", top_k=args.attn_dump_top_k)
    print(f"[student] saved {out_dir}")


if __name__ == "__main__":
    main()
