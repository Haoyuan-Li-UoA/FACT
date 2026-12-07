#!/usr/bin/env python3
"""Embedding-level clinician-style fusion.

Clinical model gives the base logits. ECG full patch embeddings then learn a
task-wise gated residual correction. This keeps the clinical signal intact while
letting ECG act like a second diagnostic read.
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


class EmbeddingFusionDataset(Dataset):
    def __init__(self, df, values, observed, cls, patches, bins):
        self.df = df.reset_index(drop=True)
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.observed = torch.as_tensor(observed, dtype=torch.float32)
        self.cls = cls
        self.patches = patches
        targets = make_targets(self.df, bins)
        self.targets = {k: torch.as_tensor(v, dtype=torch.long if k == "onset" else torch.float32) for k, v in targets.items()}

    def __len__(self) -> int:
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


class ClinicalFirstEmbeddingModifier(nn.Module):
    def __init__(
        self,
        clinical_encoder: MissingAwareFeatureEncoder,
        d_model: int = 128,
        patch_dim: int = 1024,
        n_heads: int = 4,
        dropout: float = 0.15,
        n_bins: int = 5,
        gate_bias: float = -3.0,
        residual_scale: float = 1.0,
        delta_bound: float = 4.0,
    ) -> None:
        super().__init__()
        self.clinical_encoder = clinical_encoder
        self.n_bins = n_bins
        self.residual_scale = float(residual_scale)
        self.delta_bound = float(delta_bound)

        self.clinical_shared = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.clinical_prevalent_head = nn.Linear(d_model, len(DISEASES))
        self.clinical_incident_head = nn.Linear(d_model, len(DISEASES))
        self.clinical_onset_head = nn.Linear(d_model, len(DISEASES) * n_bins)

        self.patch_proj = nn.Sequential(nn.LayerNorm(patch_dim), nn.Linear(patch_dim, d_model), nn.GELU())
        self.ecg_cls_proj = nn.Sequential(nn.LayerNorm(patch_dim), nn.Linear(patch_dim, d_model), nn.GELU())
        self.clin_token_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU())
        self.cls_to_ecg = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.feat_to_ecg = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.modifier = nn.Sequential(
            nn.LayerNorm(d_model * 5 + 4),
            nn.Linear(d_model * 5 + 4, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.delta_prevalent = nn.Linear(d_model, len(DISEASES))
        self.delta_incident = nn.Linear(d_model, len(DISEASES))
        self.delta_onset = nn.Linear(d_model, len(DISEASES) * n_bins)
        self.gate_prevalent = nn.Linear(d_model, len(DISEASES))
        self.gate_incident = nn.Linear(d_model, len(DISEASES))
        self.gate_onset = nn.Linear(d_model, len(DISEASES))
        for layer in [self.gate_prevalent, self.gate_incident, self.gate_onset]:
            nn.init.constant_(layer.bias, float(gate_bias))

    def load_clinical_heads(self, state_dict: dict[str, torch.Tensor]) -> None:
        def subset(prefix: str) -> dict[str, torch.Tensor]:
            head = prefix + "."
            return {k[len(head):]: v for k, v in state_dict.items() if k.startswith(head)}

        self.clinical_shared.load_state_dict(subset("shared"))
        self.clinical_prevalent_head.load_state_dict(subset("prevalent_head"))
        self.clinical_incident_head.load_state_dict(subset("incident_head"))
        self.clinical_onset_head.load_state_dict(subset("onset_head"))
        for module in [
            self.clinical_shared,
            self.clinical_prevalent_head,
            self.clinical_incident_head,
            self.clinical_onset_head,
        ]:
            for p in module.parameters():
                p.requires_grad_(False)
            module.eval()

    def forward(self, values, observed, ecg_cls, patches):
        clin_cls, clin_tokens = self.clinical_encoder(values, observed)
        with torch.no_grad():
            base_h = self.clinical_shared(clin_cls)
            base_prev = self.clinical_prevalent_head(base_h)
            base_inc = self.clinical_incident_head(base_h)
            base_onset = self.clinical_onset_head(base_h).view(-1, len(DISEASES), self.n_bins)

        patch_tokens = self.patch_proj(patches)
        clin_tok = self.clin_token_proj(clin_tokens)
        cls_context, _ = self.cls_to_ecg(clin_cls.unsqueeze(1), patch_tokens, patch_tokens, need_weights=False)
        feat_context, _ = self.feat_to_ecg(clin_tok, patch_tokens, patch_tokens, need_weights=False)
        cls_context = cls_context.squeeze(1)
        feat_context = feat_context.mean(dim=1)
        ecg_cls_h = self.ecg_cls_proj(ecg_cls)
        base_scores = torch.cat([torch.sigmoid(base_prev), torch.sigmoid(base_inc)], dim=-1)

        h = self.modifier(torch.cat([clin_cls, cls_context, feat_context, ecg_cls_h, clin_cls * cls_context, base_scores], dim=-1))
        d_prev = self.delta_bound * torch.tanh(self.delta_prevalent(h))
        d_inc = self.delta_bound * torch.tanh(self.delta_incident(h))
        d_onset = self.delta_bound * torch.tanh(self.delta_onset(h).view(-1, len(DISEASES), self.n_bins))
        g_prev = torch.sigmoid(self.gate_prevalent(h))
        g_inc = torch.sigmoid(self.gate_incident(h))
        g_onset = torch.sigmoid(self.gate_onset(h)).unsqueeze(-1)
        return {
            "prevalent_logits": base_prev + self.residual_scale * g_prev * d_prev,
            "incident_logits": base_inc + self.residual_scale * g_inc * d_inc,
            "onset_logits": base_onset + self.residual_scale * g_onset * d_onset,
            "base_prevalent_logits": base_prev,
            "base_incident_logits": base_inc,
            "gate_prevalent": g_prev,
            "gate_incident": g_inc,
            "gate_onset": g_onset.squeeze(-1),
            "delta_prevalent": d_prev,
            "delta_incident": d_inc,
        }


def multitask_loss(outputs, targets, pos_weights, lambdas, gate_l1, delta_l2, brier_weight):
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
    prev_prob = torch.sigmoid(outputs["prevalent_logits"])
    inc_prob = torch.sigmoid(outputs["incident_logits"])
    brier = (prev_prob - prev).pow(2).mean() + (((inc_prob - inc).pow(2) * inc_mask).sum() / inc_mask.sum().clamp_min(1.0))
    gate_reg = outputs["gate_prevalent"].mean() + outputs["gate_incident"].mean()
    delta_reg = outputs["delta_prevalent"].pow(2).mean() + outputs["delta_incident"].pow(2).mean()
    total = (
        float(lambdas["prevalent"]) * bce_prev
        + float(lambdas["incident"]) * bce_inc
        + float(lambdas["onset"]) * ce_onset
        + float(brier_weight) * brier
        + float(gate_l1) * gate_reg
        + float(delta_l2) * delta_reg
    )
    return total, {
        "prev_loss": float(bce_prev.detach()),
        "inc_loss": float(bce_inc.detach()),
        "onset_loss": float(ce_onset.detach()),
        "gate_l1": float(gate_reg.detach()),
        "delta_l2": float(delta_reg.detach()),
    }


def safe_auc(y, p, kind="roc") -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = {k: [] for k in ["eid", "prev_s", "inc_s", "base_prev_s", "base_inc_s", "prev_y", "inc_y", "inc_m", "onset_y", "gate_prev", "gate_inc"]}
    for values, observed, ecg_cls, patches, targets, eids in tqdm(loader, desc="predict", leave=False):
        values, observed, ecg_cls, patches = values.to(device), observed.to(device), ecg_cls.to(device), patches.to(device)
        y = model(values, observed, ecg_cls, patches)
        out["eid"].extend(eids.tolist())
        out["prev_s"].append(torch.sigmoid(y["prevalent_logits"]).cpu().numpy())
        out["inc_s"].append(torch.sigmoid(y["incident_logits"]).cpu().numpy())
        out["base_prev_s"].append(torch.sigmoid(y["base_prevalent_logits"]).cpu().numpy())
        out["base_inc_s"].append(torch.sigmoid(y["base_incident_logits"]).cpu().numpy())
        out["gate_prev"].append(y["gate_prevalent"].cpu().numpy())
        out["gate_inc"].append(y["gate_incident"].cpu().numpy())
        out["prev_y"].append(targets["prevalent"].numpy())
        out["inc_y"].append(targets["incident"].numpy())
        out["inc_m"].append(targets["incident_mask"].numpy())
        out["onset_y"].append(targets["onset"].numpy())
    out["eid"] = np.asarray(out["eid"])
    for k in [x for x in out if x != "eid"]:
        out[k] = np.concatenate(out[k])
    return out


def evaluate_eid(pred):
    unique = np.unique(pred["eid"])
    rows = []
    metrics = {}
    for eid in unique:
        m = pred["eid"] == eid
        r = {"eid": int(eid)}
        for j, d in enumerate(DISEASES):
            for src, arr in [("base", "base_prev_s"), ("final", "prev_s")]:
                r[f"{d}_prevalent_{src}_score"] = float(pred[arr][m, j].mean())
            for src, arr in [("base", "base_inc_s"), ("final", "inc_s")]:
                r[f"{d}_incident_{src}_score"] = float(pred[arr][m, j].mean())
            r[f"{d}_prevalent_score"] = r[f"{d}_prevalent_final_score"]
            r[f"{d}_incident_score"] = r[f"{d}_incident_final_score"]
            r[f"{d}_prevalent_label"] = int(pred["prev_y"][m, j][0])
            r[f"{d}_incident_label"] = int(pred["inc_y"][m, j][0])
            r[f"{d}_incident_mask"] = int(pred["inc_m"][m, j][0])
            r[f"{d}_onset_label"] = int(pred["onset_y"][m, j][0])
            r[f"{d}_prevalent_mean_gate"] = float(pred["gate_prev"][m, j].mean())
            r[f"{d}_incident_mean_gate"] = float(pred["gate_inc"][m, j].mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    for d in DISEASES:
        py = df[f"{d}_prevalent_label"].to_numpy(int)
        im = df[f"{d}_incident_mask"].to_numpy(bool)
        iy = df.loc[im, f"{d}_incident_label"].to_numpy(int)
        for src in ["base", "final"]:
            metrics[f"{d}_prevalent_{src}_auroc"] = safe_auc(py, df[f"{d}_prevalent_{src}_score"])
            metrics[f"{d}_prevalent_{src}_auprc"] = safe_auc(py, df[f"{d}_prevalent_{src}_score"], "pr")
            metrics[f"{d}_incident_{src}_auroc"] = safe_auc(iy, df.loc[im, f"{d}_incident_{src}_score"])
            metrics[f"{d}_incident_{src}_auprc"] = safe_auc(iy, df.loc[im, f"{d}_incident_{src}_score"], "pr")
        metrics[f"{d}_prevalent_auroc"] = metrics[f"{d}_prevalent_final_auroc"]
        metrics[f"{d}_prevalent_auprc"] = metrics[f"{d}_prevalent_final_auprc"]
        metrics[f"{d}_incident_auroc"] = metrics[f"{d}_incident_final_auroc"]
        metrics[f"{d}_incident_auprc"] = metrics[f"{d}_incident_final_auprc"]
        metrics[f"{d}_prevalent_mean_gate"] = float(df[f"{d}_prevalent_mean_gate"].mean())
        metrics[f"{d}_incident_mean_gate"] = float(df[f"{d}_incident_mean_gate"].mean())
        metrics[f"{d}_n_eids"] = int(len(df))
    return metrics, df


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def make_sampler(df: pd.DataFrame, pos_frac: float) -> WeightedRandomSampler:
    labels = df["is_positive_task_sample"].fillna(0).astype(int).to_numpy()
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
    w_pos = float(pos_frac / (1.0 - pos_frac)) * float(n_neg / max(n_pos, 1))
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)


def pos_weights_from_df(df: pd.DataFrame, cap: float) -> dict[str, torch.Tensor]:
    prev_w, inc_w = [], []
    for disease in DISEASES:
        y = pd.to_numeric(df[f"years_to_{disease}"], errors="coerce").to_numpy(np.float32)
        prev = (np.isfinite(y) & (y <= 0)).astype(float)
        inc_mask = ~(np.isfinite(y) & (y <= 0))
        inc = (np.isfinite(y) & (y > 0)).astype(float)
        prev_w.append(min((len(prev) - prev.sum()) / max(prev.sum(), 1.0), cap))
        inc_w.append(min((inc_mask.sum() - inc[inc_mask].sum()) / max(inc[inc_mask].sum(), 1.0), cap))
    return {"prevalent": torch.tensor(prev_w, dtype=torch.float32), "incident": torch.tensor(inc_w, dtype=torch.float32)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-dir", default="modeling/outputs/features/pulse_patch_lowq")
    ap.add_argument("--clinical-manifest", default="modeling/outputs/manifests/clinical_ecg_matched_manifest.csv")
    ap.add_argument("--clinical-ckpt", default="modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute/multitask_best.pt")
    ap.add_argument("--clinical-preprocessor", default="modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute/preprocessor.json")
    ap.add_argument("--out-tag", default="clinical_first_embedding_modifier_lowq")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--train-pos-frac", type=float, default=0.25)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--gate-bias", type=float, default=-3.0)
    ap.add_argument("--gate-l1", type=float, default=0.005)
    ap.add_argument("--delta-l2", type=float, default=0.01)
    ap.add_argument("--delta-bound", type=float, default=4.0)
    ap.add_argument("--residual-scale", type=float, default=1.0)
    ap.add_argument("--brier-weight", type=float, default=0.05)
    ap.add_argument("--pos-weight-cap", type=float, default=20.0)
    ap.add_argument("--finetune-clinical", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    feature_dir = Path(args.feature_dir)
    meta = pd.read_csv(feature_dir / "metadata.csv", low_memory=False).reset_index().rename(columns={"index": "row_idx"})
    clin = pd.read_csv(args.clinical_manifest, low_memory=False)
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce")
    clin["eid"] = pd.to_numeric(clin["eid"], errors="coerce")
    clinical_cols = [c for c in clin.columns if c not in meta.columns or c == "eid"]
    meta = meta.merge(clin[clinical_cols], on="eid", how="left")
    bins = finite_bins([0, 1, 3, 5, 10, "inf"])
    pre = ClinicalPreprocessor.load(args.clinical_preprocessor)
    values, observed = pre.transform(meta)
    print(f"[clinical-first-embed] feature_dir={feature_dir} rows={len(meta)} eids={meta.eid.nunique()} splits={meta['split'].value_counts().to_dict()}")
    if args.dry_run:
        return

    cls = np.load(feature_dir / "cls.npy", mmap_mode="r")
    patches = np.load(feature_dir / "patches.npy", mmap_mode="r")
    ckpt = torch.load(args.clinical_ckpt, map_location="cpu")
    clinical_encoder = MissingAwareFeatureEncoder(n_features=len(pre.feature_columns), d_model=128, n_heads=4, n_layers=3, dropout=0.10)
    clinical_encoder.load_state_dict(ckpt["encoder"], strict=True)
    if not args.finetune_clinical:
        for p in clinical_encoder.parameters():
            p.requires_grad_(False)

    train_df, val_df, test_df = (meta[meta["split"] == s].copy() for s in ["train", "val", "test"])
    idx_train, idx_val, idx_test = train_df.index.to_numpy(), val_df.index.to_numpy(), test_df.index.to_numpy()

    def loader(split_df, idx, train=False):
        ds = EmbeddingFusionDataset(split_df, values[idx], observed[idx], cls, patches, bins)
        if train:
            return DataLoader(
                ds,
                batch_size=args.batch_size,
                sampler=make_sampler(split_df, args.train_pos_frac),
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
            )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    train_loader = loader(train_df, idx_train, True)
    val_loader = loader(val_df, idx_val, False)
    test_loader = loader(test_df, idx_test, False)
    model = ClinicalFirstEmbeddingModifier(
        clinical_encoder,
        dropout=args.dropout,
        n_heads=args.n_heads,
        n_bins=len(bins) - 1,
        gate_bias=args.gate_bias,
        residual_scale=args.residual_scale,
        delta_bound=args.delta_bound,
    ).to(device)
    model.load_clinical_heads(ckpt["model"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    pos_weights = pos_weights_from_df(train_df, args.pos_weight_cap)
    lambdas = {"prevalent": 1.0, "incident": 1.0, "onset": 0.25}
    out_dir = Path("modeling/outputs/models") / args.out_tag
    metric_dir = Path("modeling/outputs/metrics")
    pred_dir = Path("modeling/outputs/predictions")
    for p in [out_dir, metric_dir, pred_dir]:
        p.mkdir(parents=True, exist_ok=True)

    best, bad = -1e9, 0
    score_keys = [f"{d}_{t}_auroc" for d, t in TASKS]
    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.finetune_clinical:
            model.clinical_encoder.eval()
        losses, parts = [], []
        for values_b, obs_b, cls_b, patches_b, targets, _ in tqdm(train_loader, desc=f"clinical-first-embed train {epoch}", leave=False):
            values_b, obs_b, cls_b, patches_b = values_b.to(device), obs_b.to(device), cls_b.to(device), patches_b.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}
            opt.zero_grad(set_to_none=True)
            out = model(values_b, obs_b, cls_b, patches_b)
            loss, part = multitask_loss(out, targets, pos_weights, lambdas, args.gate_l1, args.delta_l2, args.brier_weight)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
            parts.append(part)
        val_pred = predict(model, val_loader, device)
        val_metrics, _ = evaluate_eid(val_pred)
        score = float(np.nanmean([val_metrics[k] for k in score_keys]))
        mean_parts = {k: float(np.mean([p[k] for p in parts])) for k in parts[0]} if parts else {}
        append_csv(out_dir / "history.csv", {"epoch": epoch, "train_loss": float(np.mean(losses)), **mean_parts, "val_mean_auroc": score, **{f"val_{k}": v for k, v in val_metrics.items()}})
        if score > best + 5e-4:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_score": best, "args": vars(args)}, out_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "epoch": epoch, "best_score": best, "bad": bad}, out_dir / "latest.pt")
        print(f"[clinical-first-embed] epoch={epoch} loss={np.mean(losses):.4f} val_mean={score:.4f} best={best:.4f} bad={bad}/{args.patience}", flush=True)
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
    (metric_dir / f"{args.out_tag}_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    pd.concat(frames, ignore_index=True).to_csv(pred_dir / f"{args.out_tag}_predictions.csv", index=False)
    print(json.dumps(all_metrics["test"], indent=2))


if __name__ == "__main__":
    main()
