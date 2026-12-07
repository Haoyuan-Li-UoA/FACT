#!/usr/bin/env python3
"""Clinical-first ECG reclassification analysis.

This script implements a clinician-style evaluation:

1. Use clinical score to split patients into low / medium / high risk.
2. Within each clinical stratum, use ECG score to split patients again into
   low / medium / high ECG sub-risk.
3. Evaluate 3x3 risk tables, reclassification metrics, calibration, top-risk
   enrichment and decision-curve net benefit.

It does not train encoders. It consumes existing eid-level prediction CSVs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - figures are optional
    plt = None


TASKS = [
    ("AF", "prevalent"),
    ("AF", "incident"),
    ("IHD", "prevalent"),
    ("IHD", "incident"),
]

TASK_LABELS = {
    "AF_prevalent": "AF prevalent",
    "AF_incident": "AF future-ever incident",
    "IHD_prevalent": "IHD prevalent",
    "IHD_incident": "IHD future-ever incident",
    "AF_5y_incident": "AF strict 5-year incident",
    "IHD_5y_incident": "IHD strict 5-year incident",
}


def qcut_thresholds(x: np.ndarray, qs=(1 / 3, 2 / 3)) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0, 1.0
    a, b = np.quantile(x, qs)
    if not np.isfinite(a):
        a = float(np.nanmin(x))
    if not np.isfinite(b):
        b = float(np.nanmax(x))
    if a >= b:
        # Degenerate scores. Keep a stable ordering.
        eps = max(abs(float(a)) * 1e-6, 1e-6)
        b = a + eps
    return float(a), float(b)


def assign_tertile(x: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    a, b = thresholds
    return np.where(x <= a, 0, np.where(x <= b, 1, 2)).astype(int)


def safe_auc(y: np.ndarray, score: np.ndarray, kind: str) -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    mask = np.isfinite(score)
    y = y[mask]
    score = score[mask]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y, score))
    if kind == "pr":
        return float(average_precision_score(y, score))
    raise ValueError(kind)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def read_scores(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    keep = ["eid", "split"]
    rename = {}
    for disease, task in TASKS:
        key = f"{disease}_{task}"
        score = f"{key}_score"
        label = f"{key}_label"
        if score in df.columns:
            keep.append(score)
            rename[score] = f"{key}_{prefix}_score"
        if label in df.columns and label not in keep:
            keep.append(label)
    return df[[c for c in keep if c in df.columns]].rename(columns=rename)


def load_dataset(args: argparse.Namespace) -> pd.DataFrame:
    clinical = read_scores(Path(args.clinical_pred), "clinical")
    ecg = read_scores(Path(args.ecg_pred), "ecg")
    fusion = read_scores(Path(args.fusion_pred), "fusion")

    df = clinical.copy()
    # Use ECG/fusion prediction labels as the canonical future-ever labels.
    # Some earlier clinical prediction files used a different label naming
    # convention, while ECG patch and score-fusion outputs share the current
    # master split labels used by the leaderboard.
    canonical_label_cols = []
    for disease, task in TASKS:
        lab = f"{disease}_{task}_label"
        if lab in ecg.columns:
            canonical_label_cols.append(lab)
    ecg_cols = ["eid"] + [c for c in ecg.columns if c.endswith("_ecg_score")] + canonical_label_cols
    fusion_cols = ["eid"] + [c for c in fusion.columns if c.endswith("_fusion_score")]
    df = df.merge(ecg[ecg_cols], on="eid", how="inner")
    df = df.merge(fusion[fusion_cols], on="eid", how="inner")

    for disease, task in TASKS:
        lab = f"{disease}_{task}_label"
        lab_ecg = f"{lab}_y"
        if lab_ecg in df.columns:
            df[lab] = df[lab_ecg]
            df = df.drop(columns=[lab_ecg])
        lab_clin = f"{lab}_x"
        if lab_clin in df.columns:
            df = df.drop(columns=[lab_clin])

    # Rebuild strict 5-year labels from the manifest when available.
    manifest = pd.read_csv(args.manifest, usecols=["eid", "years_to_AF", "years_to_IHD"], low_memory=False)
    manifest["eid"] = pd.to_numeric(manifest["eid"], errors="coerce").astype("Int64")
    df = df.merge(manifest.drop_duplicates("eid"), on="eid", how="left")
    for disease in ["AF", "IHD"]:
        years = pd.to_numeric(df[f"years_to_{disease}"], errors="coerce")
        prevalent = years.le(0).fillna(False)
        incident_5y = years.gt(0).fillna(False) & years.le(5).fillna(False)
        df[f"{disease}_5y_incident_label"] = np.where(prevalent, np.nan, incident_5y.astype(int))
    return df


def fit_reclassification_rules(val: pd.DataFrame, key: str) -> dict:
    clinical = val[f"{key}_clinical_score"].to_numpy(float)
    ecg = val[f"{key}_ecg_score"].to_numpy(float)
    y = val[f"{key}_label"].to_numpy(int)

    clinical_thr = qcut_thresholds(clinical)
    clinical_cat = assign_tertile(clinical, clinical_thr)
    ecg_thr_by_clinical: dict[int, tuple[float, float]] = {}
    cell_event_rate: dict[int, float] = {}
    global_rate = float(np.mean(y)) if len(y) else 0.0

    for c in [0, 1, 2]:
        mask = clinical_cat == c
        ecg_thr_by_clinical[c] = qcut_thresholds(ecg[mask]) if mask.any() else qcut_thresholds(ecg)
        ecg_cat = assign_tertile(ecg[mask], ecg_thr_by_clinical[c]) if mask.any() else np.array([], dtype=int)
        for e in [0, 1, 2]:
            cell = c * 3 + e
            cell_mask = mask.copy()
            if mask.any():
                idx = np.where(mask)[0]
                selected_idx = idx[ecg_cat == e]
                cell_mask = np.zeros(len(mask), dtype=bool)
                cell_mask[selected_idx] = True
            if cell_mask.any():
                # Laplace smoothing keeps low-count validation cells stable.
                pos = float(y[cell_mask].sum())
                n = float(cell_mask.sum())
                cell_event_rate[cell] = (pos + 0.5) / (n + 1.0)
            else:
                cell_event_rate[cell] = global_rate

    return {
        "clinical_thr": clinical_thr,
        "ecg_thr_by_clinical": ecg_thr_by_clinical,
        "cell_event_rate": cell_event_rate,
        "global_rate": global_rate,
    }


def apply_reclassification(df: pd.DataFrame, key: str, rules: dict) -> pd.DataFrame:
    clinical = df[f"{key}_clinical_score"].to_numpy(float)
    ecg = df[f"{key}_ecg_score"].to_numpy(float)
    clinical_cat = assign_tertile(clinical, tuple(rules["clinical_thr"]))
    ecg_cat = np.zeros(len(df), dtype=int)
    for c in [0, 1, 2]:
        mask = clinical_cat == c
        if mask.any():
            ecg_cat[mask] = assign_tertile(ecg[mask], tuple(rules["ecg_thr_by_clinical"][c]))
    refined_cat = clinical_cat * 3 + ecg_cat
    refined_score = np.array([rules["cell_event_rate"].get(int(x), rules["global_rate"]) for x in refined_cat], dtype=float)
    out = df.copy()
    out["clinical_risk_cat"] = clinical_cat
    out["ecg_subrisk_cat"] = ecg_cat
    out["refined_risk_cat"] = refined_cat
    out["refined_calibrated_score"] = refined_score
    return out


def categorical_nri(y: np.ndarray, old_cat: np.ndarray, new_cat: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    old_cat = np.asarray(old_cat, dtype=int)
    new_cat = np.asarray(new_cat, dtype=int)
    event = y == 1
    nonevent = y == 0
    up = new_cat > old_cat
    down = new_cat < old_cat
    e_n = int(event.sum())
    ne_n = int(nonevent.sum())
    event_up = float((up & event).sum() / e_n) if e_n else float("nan")
    event_down = float((down & event).sum() / e_n) if e_n else float("nan")
    nonevent_down = float((down & nonevent).sum() / ne_n) if ne_n else float("nan")
    nonevent_up = float((up & nonevent).sum() / ne_n) if ne_n else float("nan")
    return {
        "event_up": event_up,
        "event_down": event_down,
        "nonevent_down": nonevent_down,
        "nonevent_up": nonevent_up,
        "nri_event": event_up - event_down,
        "nri_nonevent": nonevent_down - nonevent_up,
        "nri_total": (event_up - event_down) + (nonevent_down - nonevent_up),
    }


def continuous_nri(y: np.ndarray, old_score: np.ndarray, new_score: np.ndarray) -> dict[str, float]:
    old_score = np.asarray(old_score, dtype=float)
    new_score = np.asarray(new_score, dtype=float)
    old_cat = np.zeros_like(old_score, dtype=int)
    new_cat = np.where(new_score > old_score, 1, np.where(new_score < old_score, -1, 0))
    return categorical_nri(y, old_cat, new_cat)


def idi(y: np.ndarray, old_score: np.ndarray, new_score: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    event = y == 1
    nonevent = y == 0
    if event.sum() == 0 or nonevent.sum() == 0:
        return {"old_discrimination_slope": float("nan"), "new_discrimination_slope": float("nan"), "idi": float("nan")}
    old_slope = float(np.mean(old_score[event]) - np.mean(old_score[nonevent]))
    new_slope = float(np.mean(new_score[event]) - np.mean(new_score[nonevent]))
    return {
        "old_discrimination_slope": old_slope,
        "new_discrimination_slope": new_slope,
        "idi": new_slope - old_slope,
    }


def threshold_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float]:
    pred = np.asarray(score) >= thr
    y = np.asarray(y).astype(bool)
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    tn = int((~pred & ~y).sum())
    fn = int((~pred & y).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def net_benefit(y: np.ndarray, score: np.ndarray, threshold: float) -> float:
    y = np.asarray(y).astype(int)
    pred = np.asarray(score, dtype=float) >= threshold
    n = len(y)
    if n == 0 or threshold <= 0 or threshold >= 1:
        return float("nan")
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    return tp / n - fp / n * threshold / (1 - threshold)


def topk_metrics(y: np.ndarray, score: np.ndarray, qs=(0.01, 0.05, 0.10)) -> list[dict]:
    rows = []
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    base = float(y.mean()) if len(y) else float("nan")
    for q in qs:
        n = max(int(np.ceil(len(y) * q)), 1)
        idx = np.argsort(-score)[:n]
        ppv = float(y[idx].mean()) if len(idx) else float("nan")
        rows.append({"top_fraction": q, "n": int(n), "ppv": ppv, "base_rate": base, "lift": ppv / base if base > 0 else float("nan")})
    return rows


def make_cell_table(df: pd.DataFrame, key: str) -> pd.DataFrame:
    base_rate = float(df[f"{key}_label"].mean())
    rows = []
    for c in [0, 1, 2]:
        for e in [0, 1, 2]:
            part = df[(df["clinical_risk_cat"] == c) & (df["ecg_subrisk_cat"] == e)]
            n = int(len(part))
            pos = int(part[f"{key}_label"].sum()) if n else 0
            rate = pos / n if n else float("nan")
            rows.append({
                "clinical_risk": ["low", "medium", "high"][c],
                "ecg_subrisk": ["low", "medium", "high"][e],
                "refined_risk_cat": c * 3 + e,
                "n": n,
                "positive": pos,
                "event_rate": rate,
                "base_rate": base_rate,
                "lift": rate / base_rate if base_rate > 0 and n else float("nan"),
                "mean_clinical_score": float(part[f"{key}_clinical_score"].mean()) if n else float("nan"),
                "mean_ecg_score": float(part[f"{key}_ecg_score"].mean()) if n else float("nan"),
                "mean_fusion_score": float(part[f"{key}_fusion_score"].mean()) if n else float("nan"),
                "mean_refined_calibrated_score": float(part["refined_calibrated_score"].mean()) if n else float("nan"),
            })
    return pd.DataFrame(rows)


def save_heatmap(cell_table: pd.DataFrame, title: str, out_path: Path) -> None:
    if plt is None:
        return
    pivot = cell_table.pivot(index="clinical_risk", columns="ecg_subrisk", values="event_rate")
    pivot = pivot.loc[["high", "medium", "low"], ["low", "medium", "high"]]
    counts = cell_table.pivot(index="clinical_risk", columns="ecg_subrisk", values="n").loc[["high", "medium", "low"], ["low", "medium", "high"]]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(pivot.to_numpy(float), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(3), ["ECG low", "ECG medium", "ECG high"])
    ax.set_yticks(range(3), ["Clinical high", "Clinical medium", "Clinical low"])
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            v = pivot.iloc[i, j]
            n = int(counts.iloc[i, j])
            text = f"{v:.3f}\nn={n}" if np.isfinite(v) else f"NA\nn={n}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Observed event rate")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def calibration_table(y: np.ndarray, score: np.ndarray, model_name: str, bins: int = 10) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    ranks = pd.Series(score).rank(method="average", pct=True).to_numpy()
    bin_id = np.minimum((ranks * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        mask = bin_id == b
        if not mask.any():
            continue
        rows.append({
            "model": model_name,
            "bin": b + 1,
            "n": int(mask.sum()),
            "mean_pred": float(score[mask].mean()),
            "observed_rate": float(y[mask].mean()),
        })
    return pd.DataFrame(rows)


def evaluate_task(df: pd.DataFrame, task_key: str, label_col: str, out_dir: Path, fig_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Standardize column names for the selected label.
    work = df.copy()
    work[f"{task_key}_label"] = work[label_col]
    score_cols = [f"{task_key}_clinical_score", f"{task_key}_ecg_score", f"{task_key}_fusion_score"]
    work = work.dropna(subset=[f"{task_key}_label", "split"] + score_cols).copy()
    work[f"{task_key}_label"] = work[f"{task_key}_label"].astype(int)

    val = work[work["split"] == "val"].copy()
    test = work[work["split"] == "test"].copy()
    rules = fit_reclassification_rules(val, task_key)
    refined = apply_reclassification(test, task_key, rules)

    y = refined[f"{task_key}_label"].to_numpy(int)
    clinical = refined[f"{task_key}_clinical_score"].to_numpy(float)
    ecg = refined[f"{task_key}_ecg_score"].to_numpy(float)
    fusion = refined[f"{task_key}_fusion_score"].to_numpy(float)
    refined_score = refined["refined_calibrated_score"].to_numpy(float)
    old_cat_9 = refined["clinical_risk_cat"].to_numpy(int) * 3 + 1
    new_cat_9 = refined["refined_risk_cat"].to_numpy(int)

    summary = {
        "task": task_key,
        "task_label": TASK_LABELS.get(task_key, task_key),
        "n": int(len(refined)),
        "positive_rate": float(y.mean()) if len(y) else float("nan"),
        "clinical_auroc": safe_auc(y, clinical, "roc"),
        "clinical_auprc": safe_auc(y, clinical, "pr"),
        "ecg_auroc": safe_auc(y, ecg, "roc"),
        "ecg_auprc": safe_auc(y, ecg, "pr"),
        "fusion_auroc": safe_auc(y, fusion, "roc"),
        "fusion_auprc": safe_auc(y, fusion, "pr"),
        "refined_auroc": safe_auc(y, refined_score, "roc"),
        "refined_auprc": safe_auc(y, refined_score, "pr"),
        "clinical_brier": float(brier_score_loss(y, np.clip(clinical, 0, 1))) if len(np.unique(y)) > 1 else float("nan"),
        "fusion_brier": float(brier_score_loss(y, np.clip(fusion, 0, 1))) if len(np.unique(y)) > 1 else float("nan"),
        "refined_brier": float(brier_score_loss(y, np.clip(refined_score, 0, 1))) if len(np.unique(y)) > 1 else float("nan"),
    }
    summary.update({f"cat_{k}": v for k, v in categorical_nri(y, old_cat_9, new_cat_9).items()})
    summary.update({f"cont_fusion_{k}": v for k, v in continuous_nri(y, clinical, fusion).items()})
    summary.update({f"idi_fusion_{k}": v for k, v in idi(y, clinical, fusion).items()})
    summary.update({f"idi_refined_{k}": v for k, v in idi(y, clinical, refined_score).items()})

    cell_table = make_cell_table(refined, task_key)
    threshold_rows = []
    for model_name, score in [
        ("clinical", clinical),
        ("ecg", ecg),
        ("fusion", fusion),
        ("refined", refined_score),
    ]:
        val_score = val[f"{task_key}_{model_name if model_name != 'refined' else 'clinical'}_score"].to_numpy(float) if model_name != "refined" else None
        if model_name == "refined":
            # Use tertile boundaries on calibrated refined score in test for a
            # descriptive high-vs-rest decision threshold.
            thr = float(np.quantile(refined_score, 2 / 3))
        else:
            thr = float(np.quantile(val_score, 2 / 3))
        m = threshold_metrics(y, score, thr)
        threshold_rows.append({"task": task_key, "model": model_name, "threshold_rule": "val_high_risk_top_third", "threshold": thr, **m})

    top_rows = []
    for model_name, score in [("clinical", clinical), ("ecg", ecg), ("fusion", fusion), ("refined", refined_score)]:
        for r in topk_metrics(y, score):
            top_rows.append({"task": task_key, "model": model_name, **r})

    dca_rows = []
    thresholds = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    for thr in thresholds:
        prevalence = float(y.mean())
        treat_all = prevalence - (1 - prevalence) * thr / (1 - thr)
        for model_name, score in [("clinical", clinical), ("ecg", ecg), ("fusion", fusion), ("refined", refined_score)]:
            dca_rows.append({"task": task_key, "threshold": thr, "model": model_name, "net_benefit": net_benefit(y, score, thr)})
        dca_rows.append({"task": task_key, "threshold": thr, "model": "treat_all", "net_benefit": treat_all})
        dca_rows.append({"task": task_key, "threshold": thr, "model": "treat_none", "net_benefit": 0.0})

    cal = pd.concat(
        [
            calibration_table(y, clinical, "clinical"),
            calibration_table(y, ecg, "ecg"),
            calibration_table(y, fusion, "fusion"),
            calibration_table(y, refined_score, "refined"),
        ],
        ignore_index=True,
    )
    cal.insert(0, "task", task_key)

    safe_name = task_key.replace("/", "_")
    save_heatmap(cell_table, TASK_LABELS.get(task_key, task_key), fig_dir / f"{safe_name}_clinical_ecg_3x3_heatmap.png")
    cell_table.insert(0, "task", task_key)
    threshold_df = pd.DataFrame(threshold_rows)
    top_df = pd.DataFrame(top_rows)
    dca_df = pd.DataFrame(dca_rows)
    return summary, cell_table, threshold_df, top_df, pd.concat([dca_df, cal], ignore_index=True, sort=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical-pred", default="modeling/outputs/predictions/clinical_setmae_on_ecg_matched_split_predictions.csv")
    parser.add_argument("--ecg-pred", default="modeling/outputs/predictions/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv")
    parser.add_argument("--fusion-pred", default="modeling/outputs/predictions/score_head_gated_all_sources_s010_predictions.csv")
    parser.add_argument("--manifest", default="modeling/outputs/manifests/clinical_ecg_matched_manifest.csv")
    parser.add_argument("--out-dir", default="modeling/outputs/metrics/reclassification")
    parser.add_argument("--fig-dir", default="modeling/outputs/figures/reclassification")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args)
    summaries = []
    cell_tables = []
    threshold_tables = []
    top_tables = []
    misc_tables = []

    # Future-ever prevalent/incident tasks use existing prediction labels.
    for disease, task in TASKS:
        key = f"{disease}_{task}"
        summary, cells, thresholds, top, misc = evaluate_task(df, key, f"{key}_label", out_dir, fig_dir)
        summaries.append(summary)
        cell_tables.append(cells)
        threshold_tables.append(thresholds)
        top_tables.append(top)
        misc_tables.append(misc)

    # Strict 5-year incident tasks use rebuilt labels from years_to_*.
    for disease in ["AF", "IHD"]:
        src_key = f"{disease}_incident"
        strict_key = f"{disease}_5y_incident"
        tmp = df.rename(columns={
            f"{src_key}_clinical_score": f"{strict_key}_clinical_score",
            f"{src_key}_ecg_score": f"{strict_key}_ecg_score",
            f"{src_key}_fusion_score": f"{strict_key}_fusion_score",
        }).copy()
        summary, cells, thresholds, top, misc = evaluate_task(tmp, strict_key, f"{strict_key}_label", out_dir, fig_dir)
        summaries.append(summary)
        cell_tables.append(cells)
        threshold_tables.append(thresholds)
        top_tables.append(top)
        misc_tables.append(misc)

    summary_df = pd.DataFrame(summaries)
    cell_df = pd.concat(cell_tables, ignore_index=True)
    threshold_df = pd.concat(threshold_tables, ignore_index=True)
    top_df = pd.concat(top_tables, ignore_index=True)
    misc_df = pd.concat(misc_tables, ignore_index=True, sort=False)

    summary_df.to_csv(out_dir / "clinical_ecg_reclassification_summary.csv", index=False)
    cell_df.to_csv(out_dir / "clinical_ecg_3x3_risk_tables.csv", index=False)
    threshold_df.to_csv(out_dir / "clinical_ecg_threshold_metrics.csv", index=False)
    top_df.to_csv(out_dir / "clinical_ecg_toprisk_enrichment.csv", index=False)
    misc_df.to_csv(out_dir / "clinical_ecg_dca_and_calibration.csv", index=False)

    config = {
        "clinical_pred": args.clinical_pred,
        "ecg_pred": args.ecg_pred,
        "fusion_pred": args.fusion_pred,
        "manifest": args.manifest,
        "out_dir": str(out_dir),
        "fig_dir": str(fig_dir),
        "risk_design": "clinical tertiles first; ECG tertiles within each clinical stratum; final 3x3 risk grid",
    }
    (out_dir / "clinical_ecg_reclassification_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(summary_df.to_string(index=False))
    print(f"\nSaved outputs to {out_dir}")
    if plt is not None:
        print(f"Saved heatmaps to {fig_dir}")


if __name__ == "__main__":
    main()
