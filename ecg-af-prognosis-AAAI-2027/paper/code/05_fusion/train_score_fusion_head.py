#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-Fusion" -- the "gated" branch, p_gated,i^s
#                 ("a gate that is close to shut by default and opens only
#                 once the ECG branch is shown to improve validation
#                 performance"). MLPFusion(mode="gated") implements exactly
#                 this: gate.bias initialized to -4.0 (sigmoid(-4) ~ 0.018,
#                 i.e. closed by default) times a learned delta added as a
#                 residual on top of the clinical logit.
# Produces      : p_gated,i^s, one of the two terms blended by task-specific
#                 lambda_s into p_hat_i^s = lambda_s*p_stacked + (1-lambda_s)*
#                 p_gated (see evaluate_multiscore_fusion.py for p_stacked).
#                 TASKS lists AF alongside IHD -- same code for both diseases.
# Checklist ref : 4.13 (hidden=64, dropout=0.20, lr=3e-4, weight_decay=1e-4,
#                 batch_size=512, epochs<=80, patience=12, gate bias=-4.0,
#                 gate_l1=0.005, residual_scale=0.10).
# =============================================================================
"""Train small constrained fusion heads over existing eid-level model scores."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


TASKS = [("AF", "prevalent"), ("AF", "incident"), ("IHD", "prevalent"), ("IHD", "incident")]


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def logit_np(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def safe_auc(y, p, kind="roc") -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def read_pred(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    keep = ["eid"]
    if "split" in df.columns:
        keep.append("split")
    for d, t in TASKS:
        keep.append(f"{d}_{t}_score")
        lab = f"{d}_{t}_label"
        if lab in df.columns:
            keep.append(lab)
    out = df[[c for c in keep if c in df.columns]].copy()
    return out.rename(columns={f"{d}_{t}_score": f"{d}_{t}_score_{name}" for d, t in TASKS if f"{d}_{t}_score" in out.columns})


def merge_sources(sources: list[tuple[str, Path]], label_source: str) -> pd.DataFrame:
    frames = {name: read_pred(path, name) for name, path in sources}
    if label_source not in frames:
        raise ValueError(f"label_source={label_source} not found in sources")
    base = frames[label_source].copy()
    for name, df in frames.items():
        if name == label_source:
            continue
        cols = ["eid"] + [c for c in df.columns if c.endswith(f"_{name}")]
        base = base.merge(df[cols], on="eid", how="inner")
    return base.dropna(subset=["eid", "split"]).copy()


def add_rank_features(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for split, idx in df.groupby("split").groups.items():
        sub = df.loc[idx]
        for c in score_cols:
            df.loc[idx, f"{c}_rank"] = sub[c].rank(method="average", pct=True).to_numpy(float)
    return df


def build_xy(df: pd.DataFrame, source_names: list[str], feature_mode: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    score_cols = [f"{d}_{t}_score_{s}" for s in source_names for d, t in TASKS]
    df = df.dropna(subset=score_cols).copy()
    df = add_rank_features(df, score_cols)
    feat_cols: list[str] = []
    for c in score_cols:
        if feature_mode in {"prob", "all"}:
            feat_cols.append(c)
        if feature_mode in {"logit", "all"}:
            df[f"{c}_logit"] = logit_np(df[c].to_numpy(float))
            feat_cols.append(f"{c}_logit")
        if feature_mode in {"rank", "all"}:
            feat_cols.append(f"{c}_rank")
    label_cols = [f"{d}_{t}_label" for d, t in TASKS]
    return df, feat_cols, label_cols


def eval_scores(df: pd.DataFrame, scores: np.ndarray, label_cols: list[str], split: str) -> dict[str, float]:
    out: dict[str, float] = {}
    part = df[df["split"] == split]
    for j, (d, t) in enumerate(TASKS):
        y = part[label_cols[j]].to_numpy(int)
        p = scores[:, j]
        key = f"{d}_{t}"
        out[f"{key}_auroc"] = safe_auc(y, p, "roc")
        out[f"{key}_auprc"] = safe_auc(y, p, "pr")
        out[f"{key}_positive_rate"] = float(np.mean(y)) if len(y) else float("nan")
        out[f"{key}_n_eids"] = int(len(part))
    return out


def mean_auc(metrics: dict[str, float]) -> float:
    vals = [metrics.get(f"{d}_{t}_auroc", float("nan")) for d, t in TASKS]
    return float(np.nanmean(vals))


class MLPFusion(nn.Module):
    def __init__(self, n_in: int, hidden: int, dropout: float, mode: str, residual_scale: float) -> None:
        super().__init__()
        self.mode = mode
        self.residual_scale = float(residual_scale)
        self.backbone = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if mode == "gated":
            self.delta = nn.Linear(hidden, len(TASKS))
            self.gate = nn.Linear(hidden, len(TASKS))
            nn.init.constant_(self.gate.bias, -4.0)
        else:
            self.out = nn.Linear(hidden, len(TASKS))

    def forward(self, x: torch.Tensor, clinical_logits: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        if self.mode == "gated":
            return clinical_logits + self.residual_scale * torch.sigmoid(self.gate(h)) * self.delta(h)
        return self.out(h)


def train_mlp(args, df, feat_cols, label_cols, out_root: Path) -> tuple[dict, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[feat_cols].to_numpy(float)).astype("float32")
    x_val = scaler.transform(val[feat_cols].to_numpy(float)).astype("float32")
    x_test = scaler.transform(test[feat_cols].to_numpy(float)).astype("float32")
    y_train = train[label_cols].to_numpy(float).astype("float32")
    y_val = val[label_cols].to_numpy(float).astype("float32")
    clinical_train = logit_np(train[[f"{d}_{t}_score_clinical" for d, t in TASKS]].to_numpy(float)).astype("float32")
    clinical_val = logit_np(val[[f"{d}_{t}_score_clinical" for d, t in TASKS]].to_numpy(float)).astype("float32")
    clinical_test = logit_np(test[[f"{d}_{t}_score_clinical" for d, t in TASKS]].to_numpy(float)).astype("float32")

    pos = y_train.sum(axis=0)
    neg = len(y_train) - pos
    pos_weight = torch.tensor(neg / np.maximum(pos, 1.0), dtype=torch.float32, device=device).clamp(max=100)
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train), torch.from_numpy(clinical_train))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    model = MLPFusion(x_train.shape[1], args.hidden, args.dropout, args.mode, args.residual_scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_state = None
    best_score = -np.inf
    bad = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb, cb in train_loader:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb, cb)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            if args.mode == "gated" and args.gate_l1 > 0:
                # Mildly discourage opening the gate unless useful.
                h = model.backbone(xb)
                loss = loss + args.gate_l1 * torch.sigmoid(model.gate(h)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(x_val).to(device), torch.from_numpy(clinical_val).to(device)).cpu().numpy()
        val_scores = sigmoid_np(val_logits)
        val_metrics = eval_scores(val, val_scores, label_cols, "val")
        score = mean_auc(val_metrics)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_mean_auroc": score, **val_metrics})
        if score > best_score + 5e-4:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(f"[fusion-head][{args.out_tag}] epoch={epoch} loss={np.mean(losses):.4f} val_mean={score:.4f} best={best_score:.4f} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    split_scores = {}
    with torch.no_grad():
        for split, x, c in [("train", x_train, clinical_train), ("val", x_val, clinical_val), ("test", x_test, clinical_test)]:
            split_scores[split] = sigmoid_np(model(torch.from_numpy(x).to(device), torch.from_numpy(c).to(device)).cpu().numpy())
    metrics = {
        "source": vars(args),
        "train": eval_scores(train, split_scores["train"], label_cols, "train"),
        "val": eval_scores(val, split_scores["val"], label_cols, "val"),
        "test": eval_scores(test, split_scores["test"], label_cols, "test"),
    }
    pred_frames = []
    for split, part in [("train", train), ("val", val), ("test", test)]:
        pred = part[["eid", "split"]].copy()
        scores = split_scores[split]
        for j, (d, t) in enumerate(TASKS):
            pred[f"{d}_{t}_label"] = part[label_cols[j]].to_numpy(int)
            pred[f"{d}_{t}_score"] = scores[:, j]
        pred_frames.append(pred)
    out_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out_root / "history.csv", index=False)
    torch.save({"model": model.state_dict(), "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "feat_cols": feat_cols}, out_root / "best.pt")
    return metrics, pd.concat(pred_frames, ignore_index=True)


def train_logistic(args, df, feat_cols, label_cols) -> tuple[dict, pd.DataFrame]:
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[feat_cols].to_numpy(float))
    x_val = scaler.transform(val[feat_cols].to_numpy(float))
    x_test = scaler.transform(test[feat_cols].to_numpy(float))
    grids = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    val_scores = np.zeros((len(val), len(TASKS)))
    test_scores = np.zeros((len(test), len(TASKS)))
    train_scores = np.zeros((len(train), len(TASKS)))
    selected = {}
    for j, (d, t) in enumerate(TASKS):
        y_train = train[label_cols[j]].to_numpy(int)
        y_val = val[label_cols[j]].to_numpy(int)
        best = None
        best_auc = -np.inf
        for c in grids:
            clf = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=3000)
            clf.fit(x_train, y_train)
            pv = clf.predict_proba(x_val)[:, 1]
            auc = safe_auc(y_val, pv)
            if np.isfinite(auc) and auc > best_auc:
                best_auc = auc
                best = clf
                selected[f"{d}_{t}"] = {"C": c, "val_auroc": auc}
        train_scores[:, j] = best.predict_proba(x_train)[:, 1]
        val_scores[:, j] = best.predict_proba(x_val)[:, 1]
        test_scores[:, j] = best.predict_proba(x_test)[:, 1]
    metrics = {
        "source": vars(args) | {"selected": selected},
        "train": eval_scores(train, train_scores, label_cols, "train"),
        "val": eval_scores(val, val_scores, label_cols, "val"),
        "test": eval_scores(test, test_scores, label_cols, "test"),
    }
    frames = []
    for split, part, scores in [("train", train, train_scores), ("val", val, val_scores), ("test", test, test_scores)]:
        pred = part[["eid", "split"]].copy()
        for j, (d, t) in enumerate(TASKS):
            pred[f"{d}_{t}_label"] = part[label_cols[j]].to_numpy(int)
            pred[f"{d}_{t}_score"] = scores[:, j]
        frames.append(pred)
    return metrics, pd.concat(frames, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-tag", required=True)
    p.add_argument("--mode", choices=["logistic", "mlp", "gated"], default="logistic")
    p.add_argument("--feature-mode", choices=["prob", "logit", "rank", "all"], default="all")
    p.add_argument("--clinical-pred", default="modeling/outputs/predictions/clinical_setmae_on_ecg_matched_split_predictions.csv")
    p.add_argument("--label-source", default="patch_best")
    p.add_argument("--source", action="append", default=[])
    p.add_argument("--metric-dir", default="modeling/outputs/metrics")
    p.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    p.add_argument("--model-dir", default="modeling/outputs/models")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--residual-scale", type=float, default=0.10)
    p.add_argument("--gate-l1", type=float, default=0.005)
    args = p.parse_args()

    pred_dir = Path(args.prediction_dir)
    sources = [("clinical", Path(args.clinical_pred))]
    if args.source:
        for item in args.source:
            name, path = item.split("=", 1)
            sources.append((name, Path(path)))
    else:
        sources += [
            ("patch_best", pred_dir / "ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv"),
            ("lora_residual", pred_dir / "ecg_lora_multitask_pulse_lora_residual_lowq_r8_predictions.csv"),
            ("lora_gated", pred_dir / "ecg_lora_multitask_pulse_lora_gated_residual_lowq_r8_predictions.csv"),
            ("fusion_residual", pred_dir / "fusion_multitask_clipproj_clinbase_residual_lowq_predictions.csv"),
            ("fusion_v2", pred_dir / "fusion_multitask_clipproj_clincls_crossattn_v2_predictions.csv"),
        ]
    sources = [(n, pth) for n, pth in sources if pth.exists()]
    source_names = [n for n, _ in sources]
    df = merge_sources(sources, args.label_source)
    df, feat_cols, label_cols = build_xy(df, source_names, args.feature_mode)
    print(f"[fusion-head] out={args.out_tag} mode={args.mode} rows={len(df)} eids={df.eid.nunique()} splits={df['split'].value_counts().to_dict()} features={len(feat_cols)}")
    out_root = Path(args.model_dir) / args.out_tag
    if args.mode == "logistic":
        metrics, pred = train_logistic(args, df, feat_cols, label_cols)
    else:
        metrics, pred = train_mlp(args, df, feat_cols, label_cols, out_root)
    metric_path = Path(args.metric_dir) / f"{args.out_tag}_metrics.json"
    pred_path = Path(args.prediction_dir) / f"{args.out_tag}_predictions.csv"
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred.to_csv(pred_path, index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"[fusion-head] val_mean={mean_auc(metrics['val']):.6f} test_mean={mean_auc(metrics['test']):.6f}")
    print(f"[fusion-head] wrote {metric_path}")
    print(f"[fusion-head] wrote {pred_path}")


if __name__ == "__main__":
    main()
