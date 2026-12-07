#!/usr/bin/env python3
"""Clinical-first ECG+Clinical fusion for prognosis.

Strategy:
  1. ECG-anchored clinical score is the primary signal (already corrects for
     baseline→ECG_Date time gap via age_at_ecg and baseline_to_ecg_years).
  2. ECG score supplements the clinical signal.
  3. Fusion floor is pure clinical: beta=0 in all logit-blend grids guarantees
     val-selected performance ≥ pure clinical.

Three fusion strategies are tried per task/representation combination:
  logit_blend   -- logit_final = clinical_logit + beta * ecg_logit,  beta ∈ grid
  meta_logistic -- logistic([clinical_logit, ecg_logit])
  augmented     -- logistic([clinical_logit, ecg_logit, age_at_ecg, ecg_gap])

Best strategy + hyper-params are selected on val AUROC.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

# ── Clinical anchor prediction files (one per clinical representation) ─────────
CLINICAL_PRED_FILE = ROOT / "modeling/outputs/predictions/clinical_ecg_anchor_5y_death_noleak_predictions.csv"

# ── ECG prediction files ───────────────────────────────────────────────────────
ECG_PRED_FILES = {
    "AF": ROOT / "modeling/outputs/code15_ukb_finetune"
          / "code15_patch_cnn2_c256_afdiag_from5epmortality_lowq_epoch1_locked_ukb_ft_af_5y_death"
          / "predictions.csv",
    "IHD": ROOT / "modeling/outputs/code15_ukb_finetune"
           / "code15_patch_cnn2_c256_lr1e4_pos20_lowq_5ep_5y_mortality_ukb_ft_ihd_5y_death"
           / "predictions.csv",
}

# ── ECG feature dir for anchor features (age_at_ecg etc.) ─────────────────────
DEFAULT_ECG_FEATURE_DIR = ROOT / "modeling/outputs/features/pulse_patch_lowq"
DEFAULT_CLINICAL_FEATURES = ROOT / "ukb_all/clinical_features_raw.csv"
DEFAULT_LABELS = ROOT / "ukb_all/ecg_af_ihd_prognosis_labels.csv"

# Best clinical representation per task (from noleak results)
BEST_CLINICAL_REP = {"AF": "cls", "IHD": "token_mean"}

# Model name mapping in the noleak prediction file
CLINICAL_MODEL_NAMES = {
    "cls": "cls_score_anchor_logistic",
    "attn_pool": "attn_pool_score_anchor_logistic",
    "token_mean": "token_mean_score_anchor_logistic",
    "token_transformer": "token_transformer_score_anchor_logistic",
}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def safe_auroc(y, score) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(score, dtype=float)))


def safe_auprc(y, score) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, np.asarray(score, dtype=float)))


def score_metrics(y, score) -> dict:
    y = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=float)
    return {
        "auroc": safe_auroc(y, s),
        "auprc": safe_auprc(y, s),
        "n": int(len(y)),
        "positives": int(np.sum(y)),
    }


def load_anchor_features(feature_dir: Path, clinical_features: Path, labels: Path) -> pd.DataFrame:
    """Load age_at_ecg and baseline_to_ecg_years for the ECG-aligned cohort."""
    meta = pd.read_csv(feature_dir / "metadata.csv", usecols=["eid", "split"], low_memory=False)
    meta["eid"] = pd.to_numeric(meta["eid"], errors="coerce").astype("Int64")
    meta = meta.dropna(subset=["eid"]).drop_duplicates("eid")

    lbl = pd.read_csv(labels, low_memory=False)[["eid", "ECG_Date"]]
    lbl["eid"] = pd.to_numeric(lbl["eid"], errors="coerce").astype("Int64")
    lbl["ECG_Date"] = pd.to_datetime(lbl["ECG_Date"], errors="coerce")

    raw = pd.read_csv(clinical_features, usecols=["eid", "age", "ukb_assessment_date"], low_memory=False)
    raw["eid"] = pd.to_numeric(raw["eid"], errors="coerce").astype("Int64")
    raw["ukb_assessment_date"] = pd.to_datetime(raw["ukb_assessment_date"], errors="coerce")

    df = meta.merge(lbl, on="eid", how="left").merge(raw, on="eid", how="left")
    df["baseline_to_ecg_years"] = (df["ECG_Date"] - df["ukb_assessment_date"]).dt.days / 365.25
    df["age_at_ecg"] = pd.to_numeric(df["age"], errors="coerce") + df["baseline_to_ecg_years"]
    return df[["eid", "split", "age_at_ecg", "baseline_to_ecg_years"]].copy()


def load_data(task: str, rep: str, args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    """Return aligned {split: DataFrame} with clinical_logit, ecg_logit, anchor features, label."""
    task = task.upper()

    # Clinical anchor predictions — allow per-task file override via args
    clin_file_override = getattr(args, f"{task.lower()}_clinical_pred", None)
    clin_file = Path(clin_file_override) if clin_file_override else CLINICAL_PRED_FILE
    clin_all = pd.read_csv(clin_file, low_memory=False)
    clin_all["eid"] = pd.to_numeric(clin_all["eid"], errors="coerce").astype("Int64")
    model_name = CLINICAL_MODEL_NAMES[rep]
    # Stratified pred files may not have a "task" column (single-task output)
    task_col = clin_all.get("task", None) if hasattr(clin_all, "get") else None
    if "task" in clin_all.columns:
        clin = clin_all[(clin_all["task"] == task) & (clin_all["model"] == model_name)][
            ["eid", "split", "label", "score"]
        ].rename(columns={"score": "clinical_score"}).copy()
    else:
        clin = clin_all[clin_all["model"] == model_name][
            ["eid", "split", "label", "score"]
        ].rename(columns={"score": "clinical_score"}).copy()
    clin["clinical_logit"] = logit(clin["clinical_score"].to_numpy())

    # ECG predictions — allow per-task file override via args
    ecg_file_override = getattr(args, f"{task.lower()}_ecg_pred", None)
    ecg_file = Path(ecg_file_override) if ecg_file_override else ECG_PRED_FILES[task]
    ecg = pd.read_csv(ecg_file, low_memory=False)
    ecg["eid"] = pd.to_numeric(ecg["eid"], errors="coerce").astype("Int64")
    ecg = ecg[["eid", "split", "score"]].rename(columns={"score": "ecg_score"})
    ecg["ecg_logit"] = logit(ecg["ecg_score"].to_numpy())

    # Anchor features
    anchor = load_anchor_features(args.ecg_feature_dir, args.clinical_features, args.labels)

    merged = clin.merge(ecg, on=["eid", "split"], how="inner")
    merged = merged.merge(anchor[["eid", "age_at_ecg", "baseline_to_ecg_years"]], on="eid", how="left")

    frames = {}
    for split in ["train", "val", "test"]:
        frames[split] = merged[merged["split"] == split].copy().reset_index(drop=True)
    return frames


def strategy_logit_blend(frames: dict, beta_grid: list[float]) -> tuple[dict, str]:
    """Scan beta: logit_final = clinical_logit + beta*ecg_logit. beta=0 → pure clinical."""
    train, val = frames["train"], frames["val"]
    best_val_auroc = -1.0
    best_beta = 0.0

    for beta in beta_grid:
        val_score = val["clinical_logit"] + beta * val["ecg_logit"]
        auroc = safe_auroc(val["label"], val_score)
        if np.isfinite(auroc) and auroc > best_val_auroc:
            best_val_auroc = auroc
            best_beta = beta

    result = {}
    for split, part in frames.items():
        score = part["clinical_logit"] + best_beta * part["ecg_logit"]
        result[split] = score_metrics(part["label"], score)
    result["_params"] = {"beta": best_beta, "val_auroc": best_val_auroc}
    return result, "logit_blend"


def strategy_cv_logit_blend(frames: dict, beta_grid: list[float], n_folds: int = 5) -> tuple[dict, str]:
    """5-fold CV over train to select beta (more stable than single val for small datasets)."""
    from sklearn.model_selection import StratifiedKFold

    train = frames["train"]
    y_train = train["label"].to_numpy(int)

    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    best_cv_auroc = -1.0
    best_beta = 0.0

    for beta in beta_grid:
        fold_aurocs = []
        for fold_train_idx, fold_val_idx in kf.split(train, y_train):
            fold_val = train.iloc[fold_val_idx]
            score = fold_val["clinical_logit"] + beta * fold_val["ecg_logit"]
            auroc = safe_auroc(fold_val["label"], score)
            if np.isfinite(auroc):
                fold_aurocs.append(auroc)
        cv_auroc = float(np.mean(fold_aurocs)) if fold_aurocs else float("nan")
        if np.isfinite(cv_auroc) and cv_auroc > best_cv_auroc:
            best_cv_auroc = cv_auroc
            best_beta = beta

    result = {}
    for split, part in frames.items():
        if split.startswith("_"):
            continue
        score = part["clinical_logit"] + best_beta * part["ecg_logit"]
        result[split] = score_metrics(part["label"], score)
    result["_params"] = {"beta": best_beta, "cv_auroc": best_cv_auroc}
    return result, "cv_logit_blend"


def strategy_conditional_blend(frames: dict, alpha_grid: list[float]) -> tuple[dict, str]:
    """ECG contributes only where clinical is uncertain (p_clinical near 0.5).

    final = p_clin + alpha * uncertainty(p_clin) * (p_ecg - p_clin)
    uncertainty = 4*p*(1-p) → peaks at 1 when p=0.5, is 0 at p=0 or p=1.

    High-confidence clinical predictions are untouched; ECG supplements borderline cases.
    alpha=0 reduces to pure clinical (floor guaranteed).
    """
    val = frames["val"]
    best_val_auroc = -1.0
    best_alpha = 0.0

    for alpha in alpha_grid:
        p_clin = 1.0 / (1.0 + np.exp(-val["clinical_logit"].to_numpy()))
        p_ecg = 1.0 / (1.0 + np.exp(-val["ecg_logit"].to_numpy()))
        uncertainty = 4.0 * p_clin * (1.0 - p_clin)
        final = p_clin + alpha * uncertainty * (p_ecg - p_clin)
        auroc = safe_auroc(val["label"], final)
        if np.isfinite(auroc) and auroc > best_val_auroc:
            best_val_auroc = auroc
            best_alpha = alpha

    result = {}
    for split, part in frames.items():
        if split.startswith("_"):
            continue
        p_clin = 1.0 / (1.0 + np.exp(-part["clinical_logit"].to_numpy()))
        p_ecg = 1.0 / (1.0 + np.exp(-part["ecg_logit"].to_numpy()))
        uncertainty = 4.0 * p_clin * (1.0 - p_clin)
        final = p_clin + best_alpha * uncertainty * (p_ecg - p_clin)
        result[split] = score_metrics(part["label"], final)
    result["_params"] = {"alpha": best_alpha, "val_auroc": best_val_auroc}
    return result, "conditional_blend"


def strategy_orthogonal_ecg(frames: dict, beta_grid: list[float]) -> tuple[dict, str]:
    """Residualise ECG against clinical on train; blend only the orthogonal ECG component.

    ecg_residual = ecg_logit - (a + b * clinical_logit)  [linear regression on train]
    final_logit  = clinical_logit + beta * ecg_residual,  beta ∈ grid

    This ensures ECG contributes only its unique information uncorrelated with clinical.
    beta=0 → pure clinical (floor guaranteed).
    """
    from sklearn.linear_model import LinearRegression

    train = frames["train"]
    lr = LinearRegression()
    lr.fit(train[["clinical_logit"]], train["ecg_logit"])

    def residual(part: pd.DataFrame) -> np.ndarray:
        pred_ecg = lr.predict(part[["clinical_logit"]])
        return part["ecg_logit"].to_numpy() - pred_ecg

    val = frames["val"]
    ecg_res_val = residual(val)
    best_val_auroc = -1.0
    best_beta = 0.0

    for beta in beta_grid:
        score = val["clinical_logit"].to_numpy() + beta * ecg_res_val
        auroc = safe_auroc(val["label"], score)
        if np.isfinite(auroc) and auroc > best_val_auroc:
            best_val_auroc = auroc
            best_beta = beta

    result = {}
    for split, part in frames.items():
        if split.startswith("_"):
            continue
        res = residual(part)
        score = part["clinical_logit"].to_numpy() + best_beta * res
        result[split] = score_metrics(part["label"], score)
    result["_params"] = {
        "beta": best_beta,
        "val_auroc": best_val_auroc,
        "lr_coef": float(lr.coef_[0]),
        "lr_intercept": float(lr.intercept_),
    }
    return result, "orthogonal_ecg"


def strategy_meta_logistic(
    frames: dict,
    feature_cols: list[str],
    c_grid: list[float],
    name: str,
) -> tuple[dict, str]:
    """Logistic regression meta-learner on given feature columns."""
    train, val = frames["train"], frames["val"]

    # Impute missing anchor features with median
    medians = {c: float(train[c].median()) for c in feature_cols}
    def fill(df):
        return df[feature_cols].fillna(medians)

    best_val_auroc = -1.0
    best_c = c_grid[0]
    best_model = None

    for c in c_grid:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="lbfgs"),
        )
        model.fit(fill(train), train["label"].to_numpy(int))
        val_score = model.predict_proba(fill(val))[:, 1]
        auroc = safe_auroc(val["label"], val_score)
        if np.isfinite(auroc) and auroc > best_val_auroc:
            best_val_auroc = auroc
            best_c = c
            best_model = model

    result = {}
    for split, part in frames.items():
        score = best_model.predict_proba(fill(part))[:, 1]
        result[split] = score_metrics(part["label"], score)
    result["_params"] = {"C": best_c, "features": feature_cols, "val_auroc": best_val_auroc}
    return result, name


def run_task(task: str, args: argparse.Namespace) -> dict:
    task = task.upper()
    rep_override = getattr(args, f"{task.lower()}_clinical_rep", None)
    rep = rep_override if rep_override else BEST_CLINICAL_REP[task]
    frames = load_data(task, rep, args)

    train, val, test = frames["train"], frames["val"], frames["test"]
    print(f"\n[{task}] rep={rep}  train={len(train)} val={len(val)} test={len(test)}")
    print(f"  positives → train={int(train['label'].sum())} val={int(val['label'].sum())} test={int(test['label'].sum())}")

    # ── Baselines ──────────────────────────────────────────────────────────────
    baselines = {}
    for split, part in frames.items():
        if split.startswith("_"):
            continue
        baselines[f"clinical_only_{split}"] = score_metrics(part["label"], part["clinical_score"])
        baselines[f"ecg_only_{split}"] = score_metrics(part["label"], part["ecg_score"])

    clinical_val_auroc = safe_auroc(val["label"], val["clinical_score"])
    ecg_val_auroc = safe_auroc(val["label"], val["ecg_score"])
    print(f"  baseline val → clinical={clinical_val_auroc:.4f}  ecg={ecg_val_auroc:.4f}")

    # ── Beta grid for logit blend (always includes 0 = pure clinical floor) ───
    beta_grid = (
        [0.0]
        + [round(v, 3) for v in np.arange(0.02, 0.21, 0.02)]   # fine-grained small betas
        + [round(v, 3) for v in np.arange(0.2, 0.51, 0.05)]
        + [round(v, 3) for v in np.arange(0.5, 2.1, 0.1)]
        + [-round(v, 3) for v in np.arange(0.02, 0.21, 0.02)]   # allow slight negative
    )
    beta_grid = sorted(set(beta_grid))
    alpha_grid = [0.0] + [round(v, 2) for v in np.arange(0.1, 3.01, 0.1)]

    c_grid = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

    strategies = {}

    # Strategy 1: logit blend (val-selected)
    res, name = strategy_logit_blend(frames, beta_grid)
    strategies["logit_blend"] = res
    print(f"  logit_blend:         beta={res['_params']['beta']:.3f}  val={res['val']['auroc']:.4f}  test={res['test']['auroc']:.4f}")

    # Strategy 2: CV logit blend (5-fold CV over train, more stable)
    res_cv, _ = strategy_cv_logit_blend(frames, beta_grid)
    strategies["cv_logit_blend"] = res_cv
    print(f"  cv_logit_blend:      beta={res_cv['_params']['beta']:.3f}  cv={res_cv['_params']['cv_auroc']:.4f}  val={res_cv['val']['auroc']:.4f}  test={res_cv['test']['auroc']:.4f}")

    # Strategy 3: conditional blend (ECG only supplements uncertain clinical)
    res_cond, _ = strategy_conditional_blend(frames, alpha_grid)
    strategies["conditional_blend"] = res_cond
    print(f"  conditional_blend:   alpha={res_cond['_params']['alpha']:.2f}  val={res_cond['val']['auroc']:.4f}  test={res_cond['test']['auroc']:.4f}")

    # Strategy 4: orthogonal ECG (residual after removing clinical correlation)
    res_orth, _ = strategy_orthogonal_ecg(frames, beta_grid)
    strategies["orthogonal_ecg"] = res_orth
    print(f"  orthogonal_ecg:      beta={res_orth['_params']['beta']:.3f}  val={res_orth['val']['auroc']:.4f}  test={res_orth['test']['auroc']:.4f}")

    # Strategy 5: meta-logistic (2 features)
    res_m2, name2 = strategy_meta_logistic(
        frames, ["clinical_logit", "ecg_logit"], c_grid, "meta_logistic_2feat"
    )
    strategies["meta_logistic_2feat"] = res_m2
    print(f"  meta_logistic_2feat: C={res_m2['_params']['C']}  val={res_m2['val']['auroc']:.4f}  test={res_m2['test']['auroc']:.4f}")

    # Strategy 6: augmented meta-logistic (4 features)
    res_m4, name3 = strategy_meta_logistic(
        frames,
        ["clinical_logit", "ecg_logit", "age_at_ecg", "baseline_to_ecg_years"],
        c_grid,
        "meta_logistic_augmented",
    )
    strategies["meta_logistic_augmented"] = res_m4
    print(f"  meta_logistic_augm.: C={res_m4['_params']['C']}  val={res_m4['val']['auroc']:.4f}  test={res_m4['test']['auroc']:.4f}")

    # Strategy 7: clinical + all 4 clinical reps + ecg (ensemble clinical reps)
    all_rep_frames = {}
    clin_file_ov = getattr(args, f"{task.lower()}_clinical_pred", None)
    clin_all = pd.read_csv(Path(clin_file_ov) if clin_file_ov else CLINICAL_PRED_FILE, low_memory=False)
    clin_all["eid"] = pd.to_numeric(clin_all["eid"], errors="coerce").astype("Int64")
    ecg_file_ov = getattr(args, f"{task.lower()}_ecg_pred", None)
    ecg = pd.read_csv(Path(ecg_file_ov) if ecg_file_ov else ECG_PRED_FILES[task], low_memory=False)
    ecg["eid"] = pd.to_numeric(ecg["eid"], errors="coerce").astype("Int64")
    ecg = ecg[["eid", "split", "score"]].rename(columns={"score": "ecg_score"})

    anchor = load_anchor_features(args.ecg_feature_dir, args.clinical_features, args.labels)

    base_df = None
    for r in ["cls", "attn_pool", "token_mean", "token_transformer"]:
        mname = CLINICAL_MODEL_NAMES[r]
        sub = clin_all[(clin_all["task"] == task) & (clin_all["model"] == mname)][
            ["eid", "split", "label", "score"]
        ].rename(columns={"score": f"{r}_score"}).copy()
        sub[f"{r}_logit"] = logit(sub[f"{r}_score"].to_numpy())
        if base_df is None:
            base_df = sub
        else:
            base_df = base_df.merge(sub[["eid", "split", f"{r}_score", f"{r}_logit"]], on=["eid", "split"], how="inner")

    base_df = base_df.merge(ecg, on=["eid", "split"], how="inner")
    base_df["ecg_logit"] = logit(base_df["ecg_score"].to_numpy())
    base_df = base_df.merge(anchor[["eid", "age_at_ecg", "baseline_to_ecg_years"]], on="eid", how="left")

    all_rep_feat = (
        ["cls_logit", "attn_pool_logit", "token_mean_logit", "token_transformer_logit", "ecg_logit"]
    )
    all_rep_frames_split = {s: base_df[base_df["split"] == s].copy().reset_index(drop=True) for s in ["train", "val", "test"]}
    res4, name4 = strategy_meta_logistic(all_rep_frames_split, all_rep_feat, c_grid, "meta_all_reps_ecg")
    strategies["meta_all_reps_ecg"] = res4
    print(f"  meta_all_reps_ecg: C={res4['_params']['C']}  val={res4['val']['auroc']:.4f}  test={res4['test']['auroc']:.4f}")

    # ── Select best strategy on val AUROC ─────────────────────────────────────
    best_strategy = max(
        (k for k in strategies),
        key=lambda k: strategies[k]["val"]["auroc"] if np.isfinite(strategies[k]["val"]["auroc"]) else -1.0,
    )
    best = strategies[best_strategy]
    print(f"\n  *** BEST: {best_strategy}  val={best['val']['auroc']:.4f}  test={best['test']['auroc']:.4f}  test_auprc={best['test']['auprc']:.4f}")
    print(f"      vs clinical_only test AUROC = {baselines['clinical_only_test']['auroc']:.4f}")
    print(f"      vs ecg_only     test AUROC = {baselines['ecg_only_test']['auroc']:.4f}")

    return {
        "task": task,
        "clinical_rep": rep,
        "baselines": baselines,
        "strategies": strategies,
        "best_strategy": best_strategy,
        "best_test": best["test"],
        "best_val": best["val"],
    }


def build_summary(all_results: list[dict]) -> pd.DataFrame:
    rows = []
    for res in all_results:
        task = res["task"]
        rows.append({
            "task": task, "model": "pure_clinical",
            "auroc": res["baselines"]["clinical_only_test"]["auroc"],
            "auprc": res["baselines"]["clinical_only_test"]["auprc"],
            "n": res["baselines"]["clinical_only_test"]["n"],
            "positives": res["baselines"]["clinical_only_test"]["positives"],
        })
        rows.append({
            "task": task, "model": "pure_ecg",
            "auroc": res["baselines"]["ecg_only_test"]["auroc"],
            "auprc": res["baselines"]["ecg_only_test"]["auprc"],
            "n": res["baselines"]["ecg_only_test"]["n"],
            "positives": res["baselines"]["ecg_only_test"]["positives"],
        })
        for strat_name, strat in res["strategies"].items():
            rows.append({
                "task": task, "model": f"fusion_{strat_name}",
                "auroc": strat["test"]["auroc"],
                "auprc": strat["test"]["auprc"],
                "n": strat["test"]["n"],
                "positives": strat["test"]["positives"],
                "val_auroc": strat["val"]["auroc"],
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["AF", "IHD"])
    parser.add_argument("--ecg-feature-dir", type=Path, default=DEFAULT_ECG_FEATURE_DIR)
    parser.add_argument("--clinical-features", type=Path, default=DEFAULT_CLINICAL_FEATURES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out-tag", default="clinical_ecg_anchor_fusion_prognosis")
    # Per-task overrides (useful for stratified IHD experiments)
    parser.add_argument("--ihd-clinical-pred", default=None,
                        help="Override IHD clinical prediction CSV path")
    parser.add_argument("--ihd-ecg-pred", default=None,
                        help="Override IHD ECG prediction CSV path")
    parser.add_argument("--ihd-clinical-rep", default=None,
                        choices=["cls", "attn_pool", "token_mean", "token_transformer"],
                        help="Override IHD clinical representation (default: token_mean)")
    args = parser.parse_args()

    metric_dir = ROOT / "modeling/outputs/metrics"
    pred_dir = ROOT / "modeling/outputs/predictions"
    metric_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for task in [t.upper() for t in args.tasks]:
        result = run_task(task, args)
        all_results.append(result)

    # Save full JSON metrics
    out_json = metric_dir / f"{args.out_tag}_metrics.json"
    out_json.write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k != "strategies"} for r in all_results]
            + [{"strategies": {r["task"]: r["strategies"]}} for r in all_results],
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save summary CSV
    summary = build_summary(all_results)
    out_csv = metric_dir / f"{args.out_tag}_summary.csv"
    summary.to_csv(out_csv, index=False)

    print(f"\n{'='*60}")
    print("FINAL SUMMARY (test set)")
    print('='*60)
    print(summary.to_string(index=False))
    print(f"\n[fusion] wrote {out_json}")
    print(f"[fusion] wrote {out_csv}")


if __name__ == "__main__":
    main()
