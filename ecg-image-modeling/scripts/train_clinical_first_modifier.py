#!/usr/bin/env python3
"""Train a clinician-style clinical-first ECG modifier.

The model follows the workflow suggested by clinicians:

1. Clinical score is the primary risk estimate.
2. Clinical score defines low / medium / high risk strata.
3. ECG score is used by stratum-specific experts to make a small gated
   correction to the clinical logit.

This is intentionally score-level and conservative. It is designed to test the
architecture/decision logic before moving to a heavier embedding-level version.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


TASKS = [
    ("AF", "prevalent"),
    ("AF", "incident"),
    ("IHD", "prevalent"),
    ("IHD", "incident"),
]


def logit_np(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=float), -50, 50)))


def safe_metric(y: np.ndarray, score: np.ndarray, kind: str) -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    if kind == "pr":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


def q_thresholds(x: np.ndarray) -> tuple[float, float]:
    a, b = np.quantile(np.asarray(x, dtype=float), [1 / 3, 2 / 3])
    if a >= b:
        b = a + max(abs(a) * 1e-6, 1e-6)
    return float(a), float(b)


def assign_strata(x: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    a, b = thresholds
    x = np.asarray(x, dtype=float)
    return np.where(x <= a, 0, np.where(x <= b, 1, 2)).astype(np.int64)


def rank01_by_split(df: pd.DataFrame, col: str) -> pd.Series:
    out = pd.Series(index=df.index, dtype=float)
    for _, idx in df.groupby("split").groups.items():
        out.loc[idx] = df.loc[idx, col].rank(method="average", pct=True).to_numpy(float)
    return out


def load_data(args: argparse.Namespace) -> pd.DataFrame:
    clinical = pd.read_csv(args.clinical_pred, low_memory=False)
    ecg = pd.read_csv(args.ecg_pred, low_memory=False)
    clinical["eid"] = pd.to_numeric(clinical["eid"], errors="coerce").astype("Int64")
    ecg["eid"] = pd.to_numeric(ecg["eid"], errors="coerce").astype("Int64")
    keep_c = ["eid"] + [f"{d}_{t}_score" for d, t in TASKS]
    keep_e = ["eid", "split"]
    for d, t in TASKS:
        keep_e.append(f"{d}_{t}_score")
        keep_e.append(f"{d}_{t}_label")
    c = clinical[[x for x in keep_c if x in clinical.columns]].rename(
        columns={f"{d}_{t}_score": f"{d}_{t}_clinical_score" for d, t in TASKS}
    )
    e = ecg[[x for x in keep_e if x in ecg.columns]].rename(
        columns={f"{d}_{t}_score": f"{d}_{t}_ecg_score" for d, t in TASKS}
    )
    df = e.merge(c, on="eid", how="inner").dropna(subset=["split"]).copy()
    for d, t in TASKS:
        key = f"{d}_{t}"
        df[f"{key}_clinical_logit"] = logit_np(df[f"{key}_clinical_score"].to_numpy(float))
        df[f"{key}_ecg_logit"] = logit_np(df[f"{key}_ecg_score"].to_numpy(float))
        df[f"{key}_clinical_rank"] = rank01_by_split(df, f"{key}_clinical_score")
        df[f"{key}_ecg_rank"] = rank01_by_split(df, f"{key}_ecg_score")
        df[f"{key}_rank_delta"] = df[f"{key}_ecg_rank"] - df[f"{key}_clinical_rank"]
        df[f"{key}_logit_delta"] = df[f"{key}_ecg_logit"] - df[f"{key}_clinical_logit"]
    return df


class ClinicalFirstModifier(nn.Module):
    def __init__(self, n_in: int, hidden: int, dropout: float, gate_bias: float, delta_bound: float) -> None:
        super().__init__()
        self.delta_bound = float(delta_bound)
        self.shared = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.delta_heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(3)])
        self.gate_heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(3)])
        for head in self.gate_heads:
            nn.init.constant_(head.bias, gate_bias)

    def forward(self, x: torch.Tensor, clinical_logit: torch.Tensor, stratum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        deltas = torch.cat([head(h) for head in self.delta_heads], dim=1)
        gates = torch.cat([head(h) for head in self.gate_heads], dim=1)
        idx = stratum.long().clamp(0, 2).view(-1, 1)
        delta = torch.gather(deltas, 1, idx).squeeze(1)
        gate = torch.sigmoid(torch.gather(gates, 1, idx).squeeze(1))
        delta = self.delta_bound * torch.tanh(delta)
        final_logit = clinical_logit + gate * delta
        return final_logit, gate, delta


def pairwise_rank_loss(logits: torch.Tensor, y: torch.Tensor, stratum: torch.Tensor, max_pairs: int = 4096) -> torch.Tensor:
    losses = []
    for s in [0, 1, 2]:
        mask = stratum == s
        pos = logits[mask & (y > 0.5)]
        neg = logits[mask & (y <= 0.5)]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # Deterministic subsampling via leading elements after DataLoader shuffle.
        n_pairs = min(len(pos) * len(neg), max_pairs)
        pi = torch.arange(n_pairs, device=logits.device) % len(pos)
        ni = torch.arange(n_pairs, device=logits.device) % len(neg)
        losses.append(torch.nn.functional.softplus(-(pos[pi] - neg[ni])).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def build_task_arrays(df: pd.DataFrame, task_key: str, thresholds: tuple[float, float] | None = None):
    feat_cols = [
        f"{task_key}_clinical_score",
        f"{task_key}_ecg_score",
        f"{task_key}_clinical_logit",
        f"{task_key}_ecg_logit",
        f"{task_key}_clinical_rank",
        f"{task_key}_ecg_rank",
        f"{task_key}_rank_delta",
        f"{task_key}_logit_delta",
    ]
    work = df.dropna(subset=feat_cols + [f"{task_key}_label", "split"]).copy()
    train = work[work["split"] == "train"]
    if thresholds is None:
        thresholds = q_thresholds(train[f"{task_key}_clinical_score"].to_numpy(float))
    stratum = assign_strata(work[f"{task_key}_clinical_score"].to_numpy(float), thresholds)
    for s in [0, 1, 2]:
        work[f"{task_key}_stratum_{s}"] = (stratum == s).astype(float)
        feat_cols.append(f"{task_key}_stratum_{s}")
    # Interactions let each stratum learn different score geometry even before
    # the expert heads are selected.
    for s in [0, 1, 2]:
        work[f"{task_key}_ecg_rank_x_s{s}"] = work[f"{task_key}_ecg_rank"] * work[f"{task_key}_stratum_{s}"]
        work[f"{task_key}_delta_x_s{s}"] = work[f"{task_key}_rank_delta"] * work[f"{task_key}_stratum_{s}"]
        feat_cols.extend([f"{task_key}_ecg_rank_x_s{s}", f"{task_key}_delta_x_s{s}"])
    work[f"{task_key}_clinical_stratum"] = stratum
    return work, feat_cols, thresholds


def evaluate_split(model, part: pd.DataFrame, feat_cols: list[str], scaler: StandardScaler, task_key: str, device: torch.device) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    x = scaler.transform(part[feat_cols].to_numpy(float)).astype("float32")
    c = part[f"{task_key}_clinical_logit"].to_numpy("float32")
    s = part[f"{task_key}_clinical_stratum"].to_numpy("int64")
    y = part[f"{task_key}_label"].to_numpy(int)
    model.eval()
    with torch.no_grad():
        logits, gates, deltas = model(
            torch.from_numpy(x).to(device),
            torch.from_numpy(c).to(device),
            torch.from_numpy(s).to(device),
        )
    score = sigmoid_np(logits.cpu().numpy())
    metrics = {
        "auroc": safe_metric(y, score, "roc"),
        "auprc": safe_metric(y, score, "pr"),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "brier": float(brier_score_loss(y, np.clip(score, 0, 1))) if len(np.unique(y)) > 1 else float("nan"),
        "mean_gate": float(gates.mean().detach().cpu()),
        "mean_abs_delta": float(deltas.abs().mean().detach().cpu()),
    }
    return metrics, score, gates.cpu().numpy(), deltas.cpu().numpy()


def train_task(args: argparse.Namespace, df: pd.DataFrame, disease: str, task: str, model_dir: Path) -> tuple[dict, pd.DataFrame]:
    task_key = f"{disease}_{task}"
    work, feat_cols, thresholds = build_task_arrays(df, task_key)
    train = work[work["split"] == "train"].copy()
    val = work[work["split"] == "val"].copy()
    test = work[work["split"] == "test"].copy()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[feat_cols].to_numpy(float)).astype("float32")
    y_train = train[f"{task_key}_label"].to_numpy("float32")
    c_train = train[f"{task_key}_clinical_logit"].to_numpy("float32")
    s_train = train[f"{task_key}_clinical_stratum"].to_numpy("int64")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model = ClinicalFirstModifier(len(feat_cols), args.hidden, args.dropout, args.gate_bias, args.delta_bound).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    pos_weight = torch.tensor(min(neg / max(pos, 1.0), args.max_pos_weight), dtype=torch.float32, device=device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train), torch.from_numpy(c_train), torch.from_numpy(s_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    best_state = None
    best_score = -np.inf
    bad = 0
    history = []
    model_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb, cb, sb in loader:
            xb, yb, cb, sb = xb.to(device), yb.to(device), cb.to(device), sb.to(device)
            opt.zero_grad(set_to_none=True)
            logits, gates, deltas = model(xb, cb, sb)
            bce = nn.functional.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            prob = torch.sigmoid(logits)
            brier = torch.mean((prob - yb).pow(2))
            rank = pairwise_rank_loss(logits, yb, sb, max_pairs=args.max_rank_pairs)
            gate_l1 = gates.mean()
            delta_l2 = deltas.pow(2).mean()
            loss = (
                bce
                + args.brier_weight * brier
                + args.rank_weight * rank
                + args.gate_l1 * gate_l1
                + args.delta_l2 * delta_l2
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        val_metrics, _, _, _ = evaluate_split(model, val, feat_cols, scaler, task_key, device)
        score = val_metrics["auroc"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(
            f"[clinical-first][{task_key}] epoch={epoch} loss={np.mean(losses):.4f} "
            f"val_auc={score:.4f} best={best_score:.4f} bad={bad}/{args.patience}",
            flush=True,
        )
        if np.isfinite(score) and score > best_score + args.min_delta:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = {"task": task_key, "thresholds": list(thresholds), "feature_cols": feat_cols}
    preds = []
    for split_name, part in [("train", train), ("val", val), ("test", test)]:
        split_metrics, score, gate, delta = evaluate_split(model, part, feat_cols, scaler, task_key, device)
        metrics[split_name] = split_metrics
        pred = part[["eid", "split", f"{task_key}_label", f"{task_key}_clinical_score", f"{task_key}_ecg_score", f"{task_key}_clinical_stratum"]].copy()
        pred = pred.rename(columns={f"{task_key}_label": "label", f"{task_key}_clinical_score": "clinical_score", f"{task_key}_ecg_score": "ecg_score", f"{task_key}_clinical_stratum": "clinical_stratum"})
        pred["task"] = task_key
        pred["score"] = score
        pred["gate"] = gate
        pred["delta"] = delta
        preds.append(pred)
    pd.DataFrame(history).to_csv(model_dir / f"{task_key}_history.csv", index=False)
    torch.save(
        {
            "model": model.state_dict(),
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "feature_cols": feat_cols,
            "thresholds": thresholds,
            "args": vars(args),
        },
        model_dir / f"{task_key}_best.pt",
    )
    return metrics, pd.concat(preds, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clinical-pred", default="modeling/outputs/predictions/clinical_setmae_on_ecg_matched_split_predictions.csv")
    p.add_argument("--ecg-pred", default="modeling/outputs/predictions/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv")
    p.add_argument("--out-tag", default="clinical_first_modifier_clin_patch_score")
    p.add_argument("--metric-dir", default="modeling/outputs/metrics")
    p.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    p.add_argument("--model-dir", default="modeling/outputs/models")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=18)
    p.add_argument("--min-delta", type=float, default=5e-4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=2e-4)
    p.add_argument("--gate-bias", type=float, default=-3.0)
    p.add_argument("--delta-bound", type=float, default=3.0)
    p.add_argument("--gate-l1", type=float, default=0.005)
    p.add_argument("--delta-l2", type=float, default=0.01)
    p.add_argument("--brier-weight", type=float, default=0.15)
    p.add_argument("--rank-weight", type=float, default=0.10)
    p.add_argument("--max-rank-pairs", type=int, default=4096)
    p.add_argument("--max-pos-weight", type=float, default=100.0)
    args = p.parse_args()

    df = load_data(args)
    model_root = Path(args.model_dir) / args.out_tag
    metrics = {"source": vars(args), "tasks": {}}
    pred_frames = []
    for disease, task in TASKS:
        task_metrics, task_pred = train_task(args, df, disease, task, model_root)
        metrics["tasks"][f"{disease}_{task}"] = task_metrics
        pred_frames.append(task_pred)

    # Convert long task predictions to the project-standard wide format.
    long_pred = pd.concat(pred_frames, ignore_index=True)
    base = long_pred[["eid", "split"]].drop_duplicates().copy()
    for disease, task in TASKS:
        key = f"{disease}_{task}"
        part = long_pred[long_pred["task"] == key][["eid", "label", "score", "gate", "delta", "clinical_stratum"]]
        part = part.rename(
            columns={
                "label": f"{key}_label",
                "score": f"{key}_score",
                "gate": f"{key}_gate",
                "delta": f"{key}_delta",
                "clinical_stratum": f"{key}_clinical_stratum",
            }
        )
        base = base.merge(part, on="eid", how="left")

    for split in ["train", "val", "test"]:
        split_metrics = {}
        part = base[base["split"] == split]
        for disease, task in TASKS:
            key = f"{disease}_{task}"
            y = part[f"{key}_label"].to_numpy(int)
            s = part[f"{key}_score"].to_numpy(float)
            split_metrics[f"{key}_auroc"] = safe_metric(y, s, "roc")
            split_metrics[f"{key}_auprc"] = safe_metric(y, s, "pr")
            split_metrics[f"{key}_positive_rate"] = float(np.mean(y)) if len(y) else float("nan")
            split_metrics[f"{key}_mean_gate"] = float(part[f"{key}_gate"].mean())
            split_metrics[f"{key}_mean_abs_delta"] = float(np.abs(part[f"{key}_delta"]).mean())
        metrics[split] = split_metrics

    metric_dir = Path(args.metric_dir)
    pred_dir = Path(args.prediction_dir)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    (metric_dir / f"{args.out_tag}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    base.to_csv(pred_dir / f"{args.out_tag}_predictions.csv", index=False)
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
