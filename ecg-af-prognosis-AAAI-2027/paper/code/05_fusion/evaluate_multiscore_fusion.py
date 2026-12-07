#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Methodology, "FACT-Fusion", stage 1 ("score stacking: a set
#                 of structurally distinct first-order fusion strategies each
#                 take the two unimodal scores as input and produce an
#                 intermediate score, which a meta-learner then aggregates
#                 into p_stacked,i^s"). The candidate rules implemented here
#                 (single source; alpha-blend in probability/logit/rank
#                 space; selective gate; multi-ECG-source mean; validation-fit
#                 logistic stacking) ARE that first-order fusion bank + meta-
#                 learner; TASKS explicitly lists AF alongside IHD, i.e. this
#                 is the same code used to fuse both diseases.
# Produces      : the "2-stage score stacking" (T1) and "validation-selected
#                 rank blend" (T2) Fusion rows of Table 1, and the AF-T1/T2
#                 Fusion columns of Table 3.
# Checklist ref : 4.2 (documented hyperparameter search: alpha step=0.02 over
#                 [0,1], selective-gate topq in {0.05,...,0.50}, logistic-
#                 stacking C in {0.01,...,10.0}, selection = validation
#                 AUROC).
# =============================================================================
"""Validation-selected score fusion over clinical and multiple ECG/fusion predictors.

This script is deliberately conservative: it does not retrain image encoders. It
uses existing eid-level prediction CSV files, searches fusion rules on the
validation split task-by-task, and applies the selected rule once on test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


TASKS = [
    ("AF", "prevalent"),
    ("AF", "incident"),
    ("IHD", "prevalent"),
    ("IHD", "incident"),
]


def safe_metric(y, score, kind: str = "roc") -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    if kind == "pr":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def rank01(x: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    return s.rank(method="average", pct=True).to_numpy(float)


def read_pred(path: Path, name: str, tasks=TASKS) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    keep = ["eid"]
    if "split" in df.columns:
        keep.append("split")
    for d, t in tasks:
        keep.append(f"{d}_{t}_score")
        lab = f"{d}_{t}_label"
        if lab in df.columns:
            keep.append(lab)
    out = df[[c for c in keep if c in df.columns]].copy()
    rename = {}
    for d, t in tasks:
        score = f"{d}_{t}_score"
        if score in out.columns:
            rename[score] = f"{d}_{t}_score_{name}"
    out = out.rename(columns=rename)
    return out


def merge_sources(sources: list[tuple[str, Path]], label_source: str) -> pd.DataFrame:
    frames = {name: read_pred(path, name) for name, path in sources}
    if label_source not in frames:
        raise ValueError(f"label_source={label_source} not among sources")
    base = frames[label_source].copy()
    # Keep split and labels from label_source, usually ECG/fusion matched split.
    for name, df in frames.items():
        if name == label_source:
            continue
        cols = ["eid"] + [c for c in df.columns if c.endswith(f"_{name}")]
        base = base.merge(df[cols], on="eid", how="inner")
    base = base.dropna(subset=["eid", "split"]).copy()
    return base


def choose_best_rule(
    df: pd.DataFrame,
    disease: str,
    task: str,
    source_names: list[str],
    alpha_grid: np.ndarray,
    topq_grid: list[float],
) -> tuple[dict, np.ndarray]:
    key = f"{disease}_{task}"
    val = df[df["split"] == "val"].copy()
    y = val[f"{key}_label"].to_numpy(int)

    candidates: list[tuple[str, dict, np.ndarray]] = []
    for src in source_names:
        candidates.append(("single", {"source": src}, val[f"{key}_score_{src}"].to_numpy(float)))

    clinical = val[f"{key}_score_clinical"].to_numpy(float)
    for src in source_names:
        if src == "clinical":
            continue
        ecg = val[f"{key}_score_{src}"].to_numpy(float)
        for alpha in alpha_grid:
            candidates.append(("alpha_prob", {"source": src, "alpha": float(alpha)}, (1.0 - alpha) * clinical + alpha * ecg))
            candidates.append(("alpha_logit", {"source": src, "alpha": float(alpha)}, sigmoid((1.0 - alpha) * logit(clinical) + alpha * logit(ecg))))
            candidates.append(("alpha_rank", {"source": src, "alpha": float(alpha)}, (1.0 - alpha) * rank01(clinical) + alpha * rank01(ecg)))
        conf = np.abs(logit(ecg))
        for q in topq_grid:
            thr = np.quantile(conf, 1.0 - q)
            mask = conf >= thr
            for alpha in alpha_grid:
                s = clinical.copy()
                s[mask] = (1.0 - alpha) * clinical[mask] + alpha * ecg[mask]
                candidates.append(("selective_gate", {"source": src, "alpha": float(alpha), "topq": float(q)}, s))

    # Equal/weighted averages across all non-clinical sources.
    ecg_sources = [s for s in source_names if s != "clinical"]
    if ecg_sources:
        ecg_mean = np.mean([val[f"{key}_score_{s}"].to_numpy(float) for s in ecg_sources], axis=0)
        for alpha in alpha_grid:
            candidates.append(("alpha_all_ecg_mean", {"sources": ecg_sources, "alpha": float(alpha)}, (1.0 - alpha) * clinical + alpha * ecg_mean))

    # Validation-fit logistic stacking. This is intentionally reported as a
    # separate strategy because it can be more optimistic than one-parameter
    # score blending.
    x_cols = [f"{key}_score_{s}" for s in source_names]
    x = val[x_cols].to_numpy(float)
    if len(np.unique(y)) == 2 and x.shape[0] >= 50:
        for c in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
            scaler = StandardScaler()
            xs = scaler.fit_transform(logit(x))
            try:
                clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, solver="lbfgs")
                clf.fit(xs, y)
                pred = clf.predict_proba(xs)[:, 1]
                candidates.append(("val_logistic_stack", {"sources": source_names, "C": float(c)}, pred))
            except Exception:
                pass

    best = None
    best_auc = -np.inf
    for method, params, score in candidates:
        auc = safe_metric(y, score, "roc")
        if np.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best = {"method": method, "params": params, "val_auroc": float(auc)}
    if best is None:
        raise RuntimeError(f"No valid fusion candidate for {key}")
    return best, y


def apply_rule(df: pd.DataFrame, disease: str, task: str, source_names: list[str], rule: dict, split: str) -> np.ndarray:
    key = f"{disease}_{task}"
    part = df[df["split"] == split].copy()
    clinical = part[f"{key}_score_clinical"].to_numpy(float)
    method = rule["method"]
    params = rule["params"]
    if method == "single":
        return part[f"{key}_score_{params['source']}"].to_numpy(float)
    if method in {"alpha_prob", "alpha_logit", "alpha_rank", "selective_gate"}:
        src = params["source"]
        alpha = float(params["alpha"])
        ecg = part[f"{key}_score_{src}"].to_numpy(float)
        if method == "alpha_prob":
            return (1.0 - alpha) * clinical + alpha * ecg
        if method == "alpha_logit":
            return sigmoid((1.0 - alpha) * logit(clinical) + alpha * logit(ecg))
        if method == "alpha_rank":
            return (1.0 - alpha) * rank01(clinical) + alpha * rank01(ecg)
        conf = np.abs(logit(ecg))
        thr = np.quantile(conf, 1.0 - float(params["topq"]))
        mask = conf >= thr
        s = clinical.copy()
        s[mask] = (1.0 - alpha) * clinical[mask] + alpha * ecg[mask]
        return s
    if method == "alpha_all_ecg_mean":
        alpha = float(params["alpha"])
        ecg_mean = np.mean([part[f"{key}_score_{s}"].to_numpy(float) for s in params["sources"]], axis=0)
        return (1.0 - alpha) * clinical + alpha * ecg_mean
    if method == "val_logistic_stack":
        # Refit the selected logistic rule on val and apply to requested split.
        val = df[df["split"] == "val"].copy()
        cols = [f"{key}_score_{s}" for s in params["sources"]]
        yv = val[f"{key}_label"].to_numpy(int)
        scaler = StandardScaler()
        xv = scaler.fit_transform(logit(val[cols].to_numpy(float)))
        clf = LogisticRegression(C=float(params["C"]), class_weight="balanced", max_iter=2000, solver="lbfgs")
        clf.fit(xv, yv)
        xp = scaler.transform(logit(part[cols].to_numpy(float)))
        return clf.predict_proba(xp)[:, 1]
    raise ValueError(method)


def evaluate(df: pd.DataFrame, source_names: list[str], rules: dict, split: str) -> tuple[dict, pd.DataFrame]:
    rows = []
    metrics = {}
    part = df[df["split"] == split].copy()
    out = part[["eid", "split"]].copy()
    for d, t in TASKS:
        key = f"{d}_{t}"
        y = part[f"{key}_label"].to_numpy(int)
        score = apply_rule(df, d, t, source_names, rules[key], split)
        metrics[f"{key}_auroc"] = safe_metric(y, score, "roc")
        metrics[f"{key}_auprc"] = safe_metric(y, score, "pr")
        metrics[f"{key}_positive_rate"] = float(np.mean(y)) if len(y) else float("nan")
        metrics[f"{key}_n_eids"] = int(len(part))
        metrics[f"{key}_selected_method"] = rules[key]["method"]
        out[f"{key}_label"] = y
        out[f"{key}_score"] = score
    return metrics, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-tag", default="score_fusion_clinical_patch_lora_fusion_sweep")
    parser.add_argument("--metric-dir", default="modeling/outputs/metrics")
    parser.add_argument("--prediction-dir", default="modeling/outputs/predictions")
    parser.add_argument("--clinical-pred", default="modeling/outputs/predictions/clinical_setmae_on_ecg_matched_split_predictions.csv")
    parser.add_argument("--label-source", default="patch_best")
    parser.add_argument("--source", action="append", default=[], help="name=path CSV prediction source.")
    parser.add_argument("--alpha-step", type=float, default=0.02)
    args = parser.parse_args()

    sources = [("clinical", Path(args.clinical_pred))]
    if args.source:
        for item in args.source:
            name, path = item.split("=", 1)
            sources.append((name, Path(path)))
    else:
        pred = Path(args.prediction_dir)
        sources += [
            ("patch_best", pred / "ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv"),
            ("lora_residual", pred / "ecg_lora_multitask_pulse_lora_residual_lowq_r8_predictions.csv"),
            ("lora_gated", pred / "ecg_lora_multitask_pulse_lora_gated_residual_lowq_r8_predictions.csv"),
            ("fusion_residual", pred / "fusion_multitask_clipproj_clinbase_residual_lowq_predictions.csv"),
            ("fusion_v2", pred / "fusion_multitask_clipproj_clincls_crossattn_v2_predictions.csv"),
        ]
    sources = [(n, p) for n, p in sources if p.exists()]
    source_names = [n for n, _ in sources]
    df = merge_sources(sources, args.label_source)
    alpha_grid = np.round(np.arange(0.0, 1.0 + args.alpha_step / 2, args.alpha_step), 8)
    topq_grid = [0.05, 0.10, 0.20, 0.30, 0.50]

    rules = {}
    for d, t in TASKS:
        key = f"{d}_{t}"
        rules[key], _ = choose_best_rule(df, d, t, source_names, alpha_grid, topq_grid)

    metrics = {
        "source": {
            "sources": {n: str(p) for n, p in sources},
            "label_source": args.label_source,
            "n_overlap_eids": int(df["eid"].nunique()),
            "alpha_step": args.alpha_step,
        },
        "rules": rules,
    }
    pred_frames = []
    for split in ["train", "val", "test"]:
        metrics[split], pred = evaluate(df, source_names, rules, split)
        pred_frames.append(pred)

    metric_dir = Path(args.metric_dir)
    pred_dir = Path(args.prediction_dir)
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_path = metric_dir / f"{args.out_tag}_metrics.json"
    pred_path = pred_dir / f"{args.out_tag}_predictions.csv"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.concat(pred_frames, ignore_index=True).to_csv(pred_path, index=False)
    print(json.dumps(metrics["test"], indent=2))
    print("[multi-score-fusion] rules:")
    print(json.dumps(rules, indent=2))
    print(f"[multi-score-fusion] wrote {metric_path}")
    print(f"[multi-score-fusion] wrote {pred_path}")


if __name__ == "__main__":
    main()
