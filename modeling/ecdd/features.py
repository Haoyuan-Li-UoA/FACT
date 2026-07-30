# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Problem Formulation, the label definitions for y_i^s
#                 (prevalent/incident) and premise P2 (anchor premise).
#                 TaskSpec + task_frame() implement the eligibility filtering
#                 ("for T2 we exclude subjects whose onset time satisfies
#                 t_i^clin < t_i^d <= t_i^ecg") described in Experimental
#                 Setup; clinical_feature_columns() implements leakage
#                 exclusion so label-derived columns never enter c_i.
# Included here only as an import dependency of 02_clinical_branch/
# train_clinical_baseline.py (imported as modeling.ecdd.features); verified
# by an end-to-end synthetic-data run, see ../../DEPLOYMENT.md.
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


DEFAULT_EXCLUDE_COLUMNS = {
    "eid",
    "split",
    "image",
    "layout",
    "style",
    "status",
    "xml",
    "xml_path",
    "image_path",
    "ECG_label",
    "High_Blood_Pressure",
    "Diabetes",
    "DM_type",
    "Hyperlipidemia",
    "Ischemic_Heart_Disease",
    "HBP",
    "DM",
    "History_Lipid",
    "HBP_Date",
    "DM_Date",
    "Lipid_Date",
    "years_to_HBP_from_baseline",
    "years_to_DM_from_baseline",
}


LEAKAGE_PREFIXES = (
    "AF",
    "IHD",
    "years_to_",
    "eligible_",
    "event_",
    "diagnosis_",
    "first_occurrence",
)


LEAKAGE_SUBSTRINGS = (
    "diagnosis",
    "icd",
    "first_date",
    "first_occurrence",
    "outcome",
    "date",
    "disease",
    "hypertension",
    "diabetes",
    "hyperlipidemia",
)


@dataclass(frozen=True)
class TaskSpec:
    disease: str
    horizon_years: int = 5

    @property
    def label_col(self) -> str:
        return f"{self.disease}_{self.horizon_years}y"

    @property
    def eligible_col(self) -> str:
        return f"eligible_{self.disease}_{self.horizon_years}y"


def is_leakage_column(column: str, diseases: Iterable[str] = ("AF", "IHD")) -> bool:
    if column in DEFAULT_EXCLUDE_COLUMNS:
        return True
    lower = column.lower()
    if any(token in lower for token in LEAKAGE_SUBSTRINGS):
        return True
    if column.startswith(LEAKAGE_PREFIXES):
        return True
    for disease in diseases:
        if column == disease or column.startswith(f"{disease}_"):
            return True
    return False


def clinical_feature_columns(
    df: pd.DataFrame,
    diseases: Iterable[str] = ("AF", "IHD"),
    extra_exclude: Iterable[str] | None = None,
) -> list[str]:
    exclude = set(extra_exclude or [])
    features: list[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        if is_leakage_column(col, diseases=diseases):
            continue
        features.append(col)
    return features


def task_frame(
    df: pd.DataFrame,
    task: TaskSpec,
    strict_eligible: bool = True,
) -> pd.DataFrame:
    if task.label_col not in df.columns:
        raise KeyError(f"Missing label column: {task.label_col}")
    out = df.copy()
    if strict_eligible and task.eligible_col in out.columns:
        out = out[out[task.eligible_col].astype(bool)].copy()
    out[task.label_col] = pd.to_numeric(out[task.label_col], errors="coerce").fillna(0).astype(int)
    return out
