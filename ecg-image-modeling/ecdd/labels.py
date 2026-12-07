from __future__ import annotations

import numpy as np
import pandas as pd


def add_horizon_labels(
    df: pd.DataFrame,
    diseases: list[str],
    horizon_years: int,
    strict_incident: bool = True,
) -> pd.DataFrame:
    """Add disease-specific horizon labels and eligibility flags.

    For each disease D:
      D_5y = 1 if 0 < years_to_D <= 5
      D_5y = 0 if no D event or event occurs after 5 years
      eligible_D_5y = false when strict_incident and years_to_D <= 0

    Existing disease columns (AF/IHD) are kept as lifetime/ever labels.
    """
    out = df.copy()
    for disease in diseases:
        years_col = f"years_to_{disease}"
        label_col = f"{disease}_{horizon_years}y"
        eligible_col = f"eligible_{disease}_{horizon_years}y"
        years = pd.to_numeric(out.get(years_col), errors="coerce")
        out[label_col] = ((years > 0) & (years <= horizon_years)).astype("Int8")
        if strict_incident:
            out[eligible_col] = ~(years.notna() & (years <= 0))
        else:
            out[eligible_col] = True
        # NaN disease years are non-events and remain eligible.
        out.loc[years.isna(), eligible_col] = True
    return out


def multilabel_stratify_key(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Build a compact string key for deterministic approximate stratification."""
    parts = []
    for col in columns:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int).astype(str)
        else:
            vals = pd.Series(["0"] * len(df), index=df.index)
        parts.append(vals)
    if not parts:
        return pd.Series(["all"] * len(df), index=df.index)
    key = parts[0]
    for part in parts[1:]:
        key = key + "_" + part
    return key


def assign_splits(
    eids: pd.DataFrame,
    stratify_columns: list[str],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> pd.DataFrame:
    """Assign train/val/test by eid with deterministic approximate stratification."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("train/val/test fractions must sum to 1")
    work = eids.drop_duplicates("eid").copy()
    work["_key"] = multilabel_stratify_key(work, stratify_columns)
    rng = np.random.default_rng(seed)
    splits = []
    for _, group in work.groupby("_key", dropna=False):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        # Ensure tiny strata do not vanish entirely from train when possible.
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
        elif n == 2:
            n_train, n_val = 1, 0
        elif n == 1:
            n_train, n_val = 1, 0
        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]
        split = pd.Series(index=group.index, dtype="object")
        split.loc[train_idx] = "train"
        split.loc[val_idx] = "val"
        split.loc[test_idx] = "test"
        splits.append(split)
    work["split"] = pd.concat(splits).sort_index()
    return work.drop(columns=["_key"])

