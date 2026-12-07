#!/usr/bin/env python3
"""Single-feature leakage audit for clinical modeling manifests.

The audit fits every one-variable predictor on the train split and evaluates it
on val/test. It checks both raw feature values and missingness indicators,
because label-aware imputation often leaks through repeated values or through
missingness patterns.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.config import load_config, resolve_path  # noqa: E402
from modeling.ecdd.features import clinical_feature_columns  # noqa: E402


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(score)
    y = y[ok].astype(int)
    score = score[ok]
    if len(y) < 20 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def max_direction_auc(y: np.ndarray, score: np.ndarray) -> tuple[float, str]:
    auc = safe_auc(y, score)
    if not np.isfinite(auc):
        return float("nan"), "na"
    if auc >= 0.5:
        return auc, "positive"
    return 1.0 - auc, "negative"


def target_arrays(df: pd.DataFrame, disease: str, horizon_years: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    years = pd.to_numeric(df[f"years_to_{disease}"], errors="coerce").to_numpy(dtype=np.float32)
    finite = np.isfinite(years)
    prevalent = (finite & (years <= 0)).astype(int)
    non_prevalent = ~(finite & (years <= 0))
    incident_ever = (finite & (years > 0)).astype(int)
    incident_horizon = (finite & (years > 0) & (years <= horizon_years)).astype(int)
    return {
        f"{disease}_prevalent": (prevalent, np.ones(len(df), dtype=bool)),
        f"{disease}_incident_ever": (incident_ever, non_prevalent),
        f"{disease}_{horizon_years}y": (incident_horizon, non_prevalent),
    }


def numeric_scores(train_s: pd.Series, eval_s: pd.Series, min_non_missing: int) -> tuple[np.ndarray | None, dict]:
    train_num = pd.to_numeric(train_s, errors="coerce")
    eval_num = pd.to_numeric(eval_s, errors="coerce")
    stats = {
        "feature_type": "numeric",
        "train_non_missing": int(train_num.notna().sum()),
        "eval_non_missing": int(eval_num.notna().sum()),
        "train_unique": int(train_num.nunique(dropna=True)),
    }
    if stats["train_non_missing"] < min_non_missing or stats["eval_non_missing"] < min_non_missing:
        return None, stats
    return eval_num.to_numpy(dtype=np.float32), stats


def categorical_scores(
    train_s: pd.Series,
    train_y: np.ndarray,
    train_mask: np.ndarray,
    eval_s: pd.Series,
    min_non_missing: int,
) -> tuple[np.ndarray | None, dict]:
    train_obs = train_s.notna().to_numpy() & train_mask
    eval_obs = eval_s.notna().to_numpy()
    stats = {
        "feature_type": "categorical",
        "train_non_missing": int(train_obs.sum()),
        "eval_non_missing": int(eval_obs.sum()),
        "train_unique": int(train_s[train_obs].astype(str).nunique(dropna=True)),
    }
    if stats["train_non_missing"] < min_non_missing or stats["eval_non_missing"] < min_non_missing:
        return None, stats
    base = float(np.mean(train_y[train_mask])) if train_mask.any() else 0.0
    mapping = (
        pd.DataFrame({"x": train_s[train_mask].astype(str), "y": train_y[train_mask]})
        .dropna(subset=["x"])
        .groupby("x")["y"]
        .mean()
        .to_dict()
    )
    return eval_s.astype(str).map(mapping).fillna(base).to_numpy(dtype=np.float32), stats


def is_numeric_like(s: pd.Series) -> bool:
    non_missing = int(s.notna().sum())
    if non_missing == 0:
        return False
    numeric_non_missing = int(pd.to_numeric(s, errors="coerce").notna().sum())
    return numeric_non_missing / non_missing >= 0.90


def audit_feature_target(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature: str,
    target_name: str,
    train_y: np.ndarray,
    train_mask: np.ndarray,
    eval_y: np.ndarray,
    eval_mask: np.ndarray,
    min_non_missing: int,
) -> list[dict]:
    rows: list[dict] = []
    train_s = train_df[feature]
    eval_s = eval_df[feature]
    if is_numeric_like(train_s):
        score, stats = numeric_scores(train_s, eval_s, min_non_missing)
    else:
        score, stats = categorical_scores(train_s, train_y, train_mask, eval_s, min_non_missing)

    if score is not None:
        auc, direction = max_direction_auc(eval_y[eval_mask], score[eval_mask])
        rows.append(
            {
                "feature": feature,
                "target": target_name,
                "score_kind": "value",
                "max_direction_auc": auc,
                "direction": direction,
                **stats,
            }
        )

    train_missing = int(train_s.notna().sum())
    eval_missing = int(eval_s.notna().sum())
    if train_missing >= min_non_missing and eval_missing >= min_non_missing:
        missing_score = eval_s.notna().astype(float).to_numpy(dtype=np.float32)
        auc, direction = max_direction_auc(eval_y[eval_mask], missing_score[eval_mask])
        rows.append(
            {
                "feature": feature,
                "target": target_name,
                "score_kind": "observed_mask",
                "max_direction_auc": auc,
                "direction": direction,
                "feature_type": "missingness",
                "train_non_missing": train_missing,
                "eval_non_missing": eval_missing,
                "train_unique": int(train_s.nunique(dropna=True)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit clinical features by single-variable task performance.")
    parser.add_argument("--config", default="modeling/configs/default.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--eval-split", default="test", choices=["val", "test"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = Path(cfg["project_root"])
    diseases = list(cfg["task"]["diseases"])
    horizon = int(cfg["task"]["horizon_years"])
    audit_cfg = cfg.get("leakage_audit", {})
    auc_threshold = float(audit_cfg.get("auc_flag_threshold", 0.90))
    missing_threshold = float(audit_cfg.get("missing_auc_flag_threshold", 0.90))
    min_non_missing = int(audit_cfg.get("min_non_missing", 200))

    manifest_path = Path(args.manifest) if args.manifest else resolve_path(project_root, cfg["outputs"]["manifest_dir"]) / "clinical_full_manifest.csv"
    if not manifest_path.is_absolute():
        manifest_path = project_root / manifest_path
    out_dir = Path(args.out) if args.out else resolve_path(project_root, cfg["outputs"].get("audit_dir", "modeling/outputs/audits"))
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path, low_memory=False)
    train_df = df[df["split"] == "train"].copy()
    eval_df = df[df["split"] == args.eval_split].copy()
    features = clinical_feature_columns(df, diseases=diseases)
    rows: list[dict] = []

    train_targets = {}
    eval_targets = {}
    for disease in diseases:
        train_targets.update(target_arrays(train_df, disease, horizon))
        eval_targets.update(target_arrays(eval_df, disease, horizon))

    for feature in features:
        for target_name, (train_y, train_mask) in train_targets.items():
            eval_y, eval_mask = eval_targets[target_name]
            rows.extend(
                audit_feature_target(
                    train_df=train_df,
                    eval_df=eval_df,
                    feature=feature,
                    target_name=target_name,
                    train_y=train_y,
                    train_mask=train_mask,
                    eval_y=eval_y,
                    eval_mask=eval_mask,
                    min_non_missing=min_non_missing,
                )
            )

    audit = pd.DataFrame(rows)
    if audit.empty:
        raise RuntimeError("No audit rows were produced.")
    audit["flagged"] = (
        ((audit["score_kind"] == "value") & (audit["max_direction_auc"] >= auc_threshold))
        | ((audit["score_kind"] == "observed_mask") & (audit["max_direction_auc"] >= missing_threshold))
    )
    audit = audit.sort_values(["flagged", "max_direction_auc"], ascending=[False, False])
    detail_path = out_dir / f"clinical_single_feature_leakage_{args.eval_split}.csv"
    audit.to_csv(detail_path, index=False)

    feature_summary = (
        audit.groupby("feature", as_index=False)
        .agg(
            max_auc=("max_direction_auc", "max"),
            flagged=("flagged", "max"),
            top_target=("target", lambda x: x.iloc[0]),
            top_score_kind=("score_kind", lambda x: x.iloc[0]),
        )
        .sort_values(["flagged", "max_auc"], ascending=[False, False])
    )
    summary_path = out_dir / f"clinical_single_feature_leakage_summary_{args.eval_split}.csv"
    feature_summary.to_csv(summary_path, index=False)
    flagged = feature_summary[feature_summary["flagged"]]
    flagged_path = out_dir / f"clinical_single_feature_flagged_features_{args.eval_split}.txt"
    flagged_path.write_text("\n".join(flagged["feature"].astype(str).tolist()) + ("\n" if len(flagged) else ""), encoding="utf-8")

    payload = {
        "manifest": str(manifest_path),
        "eval_split": args.eval_split,
        "n_rows": int(len(df)),
        "n_train": int(len(train_df)),
        "n_eval": int(len(eval_df)),
        "n_features": int(len(features)),
        "auc_flag_threshold": auc_threshold,
        "missing_auc_flag_threshold": missing_threshold,
        "flagged_features": flagged["feature"].astype(str).tolist(),
        "top10": feature_summary.head(10).replace({np.nan: None}).to_dict(orient="records"),
        "detail_csv": str(detail_path),
        "summary_csv": str(summary_path),
        "flagged_txt": str(flagged_path),
    }
    json_path = out_dir / f"clinical_single_feature_leakage_{args.eval_split}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
