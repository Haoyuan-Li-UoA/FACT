#!/usr/bin/env python3
"""Feature-level fusion: clinical Set-MAE embedding cross-attends to full ECG patches."""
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

from modeling.ecdd.clinical_setmae import ClinicalPreprocessor, MissingAwareFeatureEncoder  # noqa: E402


DISEASES = ["AF", "IHD"]
TASKS = [("AF", "prevalent"), ("AF", "incident"), ("IHD", "prevalent"), ("IHD", "incident")]


def finite_bins(raw: list) -> list[float]:
    out = [float("inf") if str(x).lower() in {"inf", "infinity"} else float(x) for x in raw]
    if not math.isinf(out[-1]):
        out.append(float("inf"))
    return out


def make_targets(df: pd.DataFrame, bins: list[float]) -> dict[str, np.ndarray]:
    n, d = len(df), len(DISEASES)
    prevalent = np.zeros((n, d), dtype=np.float32)
    incident = np.zeros((n, d), dtype=np.float32)
    incident_mask = np.ones((n, d), dtype=np.float32)
    onset = np.full((n, d), -100, dtype=np.int64)
    cutoffs = np.asarray(bins[1:], dtype=np.float32)
    for j, disease in enumerate(DISEASES):
        y = pd.to_numeric(df[f"years_to_{disease}"], errors="coerce").to_numpy(np.float32)
        prev = np.isfinite(y) & (y <= 0)
        inc = np.isfinite(y) & (y > 0)
        prevalent[:, j] = prev.astype(np.float32)
        incident[:, j] = inc.astype(np.float32)
        incident_mask[:, j] = (~prev).astype(np.float32)
        onset[inc, j] = np.searchsorted(cutoffs, y[inc]).astype(np.int64)
    return {"prevalent": prevalent, "incident": incident, "incident_mask": incident_mask, "onset": onset}


class FusionDataset(Dataset):
    def __init__(self, df, values, observed, cls, patches, bins):
        self.df = df.reset_index(drop=True)
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.observed = torch.as_tensor(observed, dtype=torch.float32)
        self.cls = cls
        self.patches = patches
        t = make_targets(self.df, bins)
        self.targets = {k: torch.as_tensor(v, dtype=torch.long if k == "onset" else torch.float32) for k, v in t.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row_idx = int(self.df.iloc[idx]["row_idx"])
        targets = {k: v[idx] for k, v in self.targets.items()}
        return (
            self.values[idx],
            self.observed[idx],
            torch.as_tensor(self.cls[row_idx], dtype=torch.float32),
            torch.as_tensor(self.patches[row_idx], dtype=torch.float32),
            targets,
            int(self.df.iloc[idx]["eid"]),
        )


class ClinicalPatchCrossAttention(nn.Module):
    def __init__(self, clinical_encoder, d_model=128, patch_dim=1024, dropout=0.15, n_heads=4, n_bins=5):
        super().__init__()
        self.clinical_encoder = clinical_encoder
        self.patch_proj = nn.Sequential(nn.LayerNorm(patch_dim), nn.Linear(patch_dim, d_model), nn.GELU())
        self.cls_proj = nn.Sequential(nn.LayerNorm(patch_dim), nn.Linear(patch_dim, d_model), nn.GELU())
        self.cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.shared = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.prevalent_head = nn.Linear(d_model, len(DISEASES))
        self.incident_head = nn.Linear(d_model, len(DISEASES))
        self.onset_head = nn.Linear(d_model, len(DISEASES) * n_bins)
        self.n_bins = n_bins

    def forward(self, values, observed, ecg_cls, patches):
        clin_cls, _ = self.clinical_encoder(values, observed)
        patch_tokens = self.patch_proj(patches)
        context, _ = self.cross(clin_cls.unsqueeze(1), patch_tokens, patch_tokens, need_weights=False)
        context = self.norm(context.squeeze(1) + clin_cls)
        ecg_cls_h = self.cls_proj(ecg_cls)
        h = self.shared(torch.cat([clin_cls, context, ecg_cls_h], dim=-1))
        return {
            "prevalent_logits": self.prevalent_head(h),
            "incident_logits": self.incident_head(h),
            "onset_logits": self.onset_head(h).view(-1, len(DISEASES), self.n_bins),
        }


def multitask_loss(outputs, targets, lambdas):
    prev = targets["prevalent"]
    inc = targets["incident"]
    inc_mask = targets["incident_mask"]
    onset = targets["onset"]
    bce_prev = nn.functional.binary_cross_entropy_with_logits(outputs["prevalent_logits"], prev)
    raw_inc = nn.functional.binary_cross_entropy_with_logits(outputs["incident_logits"], inc, reduction="none")
    bce_inc = (raw_inc * inc_mask).sum() / inc_mask.sum().clamp_min(1.0)
    onset_losses = []
    for j in range(outputs["onset_logits"].shape[1]):
        valid = onset[:, j] >= 0
        if valid.any():
            onset_losses.append(nn.functional.cross_entropy(outputs["onset_logits"][valid, j, :], onset[valid, j]))
    ce_onset = torch.stack(onset_losses).mean() if onset_losses else outputs["incident_logits"].sum() * 0.0
    return float(lambdas["prevalent"]) * bce_prev + float(lambdas["incident"]) * bce_inc + float(lambdas["onset"]) * ce_onset


def safe_auc(y, p, kind="roc"):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = {k: [] for k in ["eid", "prev_s", "inc_s", "onset_s", "prev_y", "inc_y", "inc_m", "onset_y"]}
    for values, observed, ecg_cls, patches, targets, eids in tqdm(loader, desc="predict", leave=False):
        values, observed, ecg_cls, patches = values.to(device), observed.to(device), ecg_cls.to(device), patches.to(device)
        y = model(values, observed, ecg_cls, patches)
        out["eid"].extend(eids.tolist())
        out["prev_s"].append(torch.sigmoid(y["prevalent_logits"]).cpu().numpy())
        out["inc_s"].append(torch.sigmoid(y["incident_logits"]).cpu().numpy())
        out["onset_s"].append(torch.softmax(y["onset_logits"], dim=-1).cpu().numpy())
        out["prev_y"].append(targets["prevalent"].numpy())
        out["inc_y"].append(targets["incident"].numpy())
        out["inc_m"].append(targets["incident_mask"].numpy())
        out["onset_y"].append(targets["onset"].numpy())
    out["eid"] = np.asarray(out["eid"])
    for k in ["prev_s", "inc_s", "onset_s", "prev_y", "inc_y", "inc_m", "onset_y"]:
        out[k] = np.concatenate(out[k])
    return out


def evaluate_eid(pred):
    eids = pred["eid"]
    unique = np.unique(eids)
    rows = []
    metrics = {}
    for eid in unique:
        m = eids == eid
        r = {"eid": int(eid)}
        for j, d in enumerate(DISEASES):
            r[f"{d}_prevalent_score"] = float(pred["prev_s"][m, j].mean())
            r[f"{d}_incident_score"] = float(pred["inc_s"][m, j].mean())
            onset_prob = pred["onset_s"][m, j, :].mean(0)
            r[f"{d}_onset_pred_bin"] = int(onset_prob.argmax())
            r[f"{d}_onset_confidence"] = float(onset_prob.max())
            r[f"{d}_prevalent_label"] = int(pred["prev_y"][m, j][0])
            r[f"{d}_incident_label"] = int(pred["inc_y"][m, j][0])
            r[f"{d}_incident_mask"] = int(pred["inc_m"][m, j][0])
            r[f"{d}_onset_label"] = int(pred["onset_y"][m, j][0])
        rows.append(r)
    df = pd.DataFrame(rows)
    for d in DISEASES:
        py = df[f"{d}_prevalent_label"].to_numpy(int)
        im = df[f"{d}_incident_mask"].to_numpy(bool)
        iy = df.loc[im, f"{d}_incident_label"].to_numpy(int)
        oy = df[f"{d}_onset_label"].to_numpy(int)
        osel = oy >= 0
        metrics[f"{d}_prevalent_auroc"] = safe_auc(py, df[f"{d}_prevalent_score"])
        metrics[f"{d}_prevalent_auprc"] = safe_auc(py, df[f"{d}_prevalent_score"], "pr")
        metrics[f"{d}_incident_auroc"] = safe_auc(iy, df.loc[im, f"{d}_incident_score"])
        metrics[f"{d}_incident_auprc"] = safe_auc(iy, df.loc[im, f"{d}_incident_score"], "pr")
        metrics[f"{d}_onset_accuracy"] = float((df.loc[osel, f"{d}_onset_pred_bin"].to_numpy(int) == oy[osel]).mean()) if osel.any() else float("nan")
        metrics[f"{d}_n_eids"] = int(len(df))
    return metrics, df


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def make_sampler(df, pos_frac):
    labels = df["is_positive_task_sample"].fillna(0).astype(int).to_numpy()
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
    w_pos = float(pos_frac / (1 - pos_frac)) * float(n_neg / max(n_pos, 1))
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-dir", default="modeling/outputs/features/pulse_patch_lowq")
    ap.add_argument("--clinical-manifest", default="modeling/outputs/manifests/clinical_ecg_matched_manifest.csv")
    ap.add_argument("--clinical-ckpt", default="modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute/multitask_best.pt")
    ap.add_argument("--clinical-preprocessor", default="modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute/preprocessor.json")
    ap.add_argument("--out-tag", default="fullpatch_clinical_crossattn_lowq")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--train-pos-frac", type=float, default=0.20)
    ap.add_argument("--freeze-clinical", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    feature_dir = Path(args.feature_dir)
    meta = pd.read_csv(feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    clin = pd.read_csv(args.clinical_manifest, low_memory=False)
    clin["eid"] = pd.to_numeric(clin["eid"], errors="coerce")
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce")
    clinical_cols = [c for c in clin.columns if c not in meta.columns or c == "eid"]
    meta = meta.merge(clin[clinical_cols], on="eid", how="left")
    bins = finite_bins([0, 1, 3, 5, 10, "inf"])
    pre = ClinicalPreprocessor.load(args.clinical_preprocessor)
    values, observed = pre.transform(meta)
    cls = np.load(feature_dir / "cls.npy", mmap_mode="r")
    patches = np.load(feature_dir / "patches.npy", mmap_mode="r")

    ckpt = torch.load(args.clinical_ckpt, map_location="cpu")
    clinical_encoder = MissingAwareFeatureEncoder(n_features=len(pre.feature_columns), d_model=128, n_heads=4, n_layers=3, dropout=0.10)
    missing, unexpected = clinical_encoder.load_state_dict(ckpt["encoder"], strict=False)
    print(f"[full-fusion] loaded clinical encoder missing={missing} unexpected={unexpected}")
    if args.freeze_clinical:
        for p in clinical_encoder.parameters():
            p.requires_grad = False

    train_df = meta[meta["split"] == "train"].copy()
    val_df = meta[meta["split"] == "val"].copy()
    test_df = meta[meta["split"] == "test"].copy()
    idx_train, idx_val, idx_test = train_df.index.to_numpy(), val_df.index.to_numpy(), test_df.index.to_numpy()

    def loader(split_df, idx, train=False):
        ds = FusionDataset(split_df, values[idx], observed[idx], cls, patches, bins)
        if train:
            return DataLoader(ds, batch_size=args.batch_size, sampler=make_sampler(split_df, args.train_pos_frac), num_workers=2, pin_memory=device.type == "cuda")
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=device.type == "cuda")

    train_loader = loader(train_df, idx_train, True)
    val_loader = loader(val_df, idx_val, False)
    test_loader = loader(test_df, idx_test, False)
    model = ClinicalPatchCrossAttention(clinical_encoder, dropout=args.dropout, n_bins=len(bins) - 1).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    lambdas = {"prevalent": 1.0, "incident": 1.0, "onset": 0.5}
    out_dir = Path("modeling/outputs/models") / args.out_tag
    metric_dir = Path("modeling/outputs/metrics")
    pred_dir = Path("modeling/outputs/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    best, bad = -1e9, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for values_b, obs_b, cls_b, patches_b, targets, _ in tqdm(train_loader, desc=f"full-fusion train {epoch}", leave=False):
            values_b, obs_b, cls_b, patches_b = values_b.to(device), obs_b.to(device), cls_b.to(device), patches_b.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}
            opt.zero_grad(set_to_none=True)
            out = model(values_b, obs_b, cls_b, patches_b)
            loss = multitask_loss(out, targets, lambdas)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        val_pred = predict(model, val_loader, device)
        val_metrics, _ = evaluate_eid(val_pred)
        score = float(np.nanmean([val_metrics[f"{d}_{t}_auroc"] for d, t in [("AF", "prevalent"), ("AF", "incident"), ("IHD", "prevalent"), ("IHD", "incident")]]))
        append_csv(out_dir / "history.csv", {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mean_auroc": score, **{f"val_{k}": v for k, v in val_metrics.items()}})
        if score > best + 5e-4:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_score": best, "args": vars(args)}, out_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "epoch": epoch, "best_score": best, "bad": bad}, out_dir / "latest.pt")
        print(f"[full-fusion] epoch={epoch} loss={np.mean(losses):.4f} val_mean={score:.4f} best={best:.4f} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break

    ck = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    all_metrics, frames = {"source": vars(args)}, []
    for split, ld in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        pred = predict(model, ld, device)
        metrics, frame = evaluate_eid(pred)
        frame["split"] = split
        all_metrics[split] = metrics
        frames.append(frame)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    (metric_dir / f"{args.out_tag}_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.concat(frames, ignore_index=True).to_csv(pred_dir / f"{args.out_tag}_predictions.csv", index=False)
    print(json.dumps(all_metrics["test"], indent=2))


if __name__ == "__main__":
    main()
