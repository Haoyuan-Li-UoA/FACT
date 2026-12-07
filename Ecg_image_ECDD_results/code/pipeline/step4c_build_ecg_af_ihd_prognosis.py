#!/usr/bin/env python3
"""Build AF/IHD ECG-anchor prognosis labels.

Definition:
  cohort = participants who already had the index disease at/before ECG
  target = adverse event or death after ECG

Medical update:
  AF should not be modeled as directly causing all-cause death. The preferred
  AF prognosis endpoints are now heart failure and stroke after ECG. Historical
  death/adverse columns are kept for traceability, but downstream AF ECG
  prognosis should use AF_ecg_prog_hf_* and AF_ecg_prog_stroke_* labels.

Outputs:
  ukb_all/ecg_af_ihd_prognosis_labels.csv
  ukb_all/ecg_af_ihd_prognosis_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
UKB_ALL = ROOT / "ukb_all"
DAYS_PER_YEAR = 365.25
DEFAULT_HORIZONS = (1, 5, 10)

DATE_COLS = [
    "AF_Date",
    "IHD_Date",
    "MI_Date",
    "HF_Date",
    "STROKE_Date",
    "CARDIAC_ARREST_Date",
    "Death_Date",
]

AF_ADVERSE_COMPONENTS = ["IHD_Date", "MI_Date", "HF_Date", "STROKE_Date", "CARDIAC_ARREST_Date"]
IHD_ADVERSE_COMPONENTS = ["AF_Date", "MI_Date", "HF_Date", "STROKE_Date", "CARDIAC_ARREST_Date"]
AF_PREFERRED_ENDPOINTS = {
    "hf": "HF_Date",
    "stroke": "STROKE_Date",
}


def years_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later - earlier).dt.days / DAYS_PER_YEAR


def first_after_anchor(df: pd.DataFrame, date_cols: list[str], anchor: pd.Series) -> pd.Series:
    dates = df[date_cols].apply(pd.to_datetime, errors="coerce")
    future = dates.where(dates.gt(anchor, axis=0))
    return future.min(axis=1)


def add_endpoint(
    out: pd.DataFrame,
    name: str,
    event_date: pd.Series,
    anchor: pd.Series,
    censor_date: pd.Timestamp,
    horizons: tuple[int, ...],
) -> None:
    event_date = pd.to_datetime(event_date, errors="coerce")
    valid_anchor = anchor.notna()
    future_event = valid_anchor & event_date.notna() & (event_date > anchor)
    observed_or_censor = event_date.where(future_event, pd.Series(censor_date, index=out.index))
    time_years = years_between(observed_or_censor, anchor)
    time_years = time_years.where(valid_anchor & (time_years >= 0))

    out[f"{name}_event"] = future_event.astype("Int8")
    out[f"{name}_time_years"] = time_years
    out[f"{name}_date"] = event_date
    for horizon in horizons:
        within = future_event & (time_years <= horizon)
        eligible = valid_anchor & time_years.notna() & ((time_years >= horizon) | within)
        out[f"{name}_{horizon}y"] = within.astype("Int8")
        out[f"{name}_{horizon}y_eligible"] = eligible.astype("Int8")


def build_labels(horizons: tuple[int, ...]) -> tuple[pd.DataFrame, dict]:
    labels = pd.read_csv(UKB_ALL / "prognosis_labels_by_eid.csv", low_memory=False)
    labels["eid"] = pd.to_numeric(labels["eid"], errors="coerce").astype("Int64")
    labels["ECG_Date"] = pd.to_datetime(labels["ECG_Date"], errors="coerce")
    for col in DATE_COLS:
        labels[col] = pd.to_datetime(labels[col], errors="coerce")

    anchor = labels["ECG_Date"]
    out = labels[["eid", "ECG_Date"] + DATE_COLS].copy()
    out["AF_ecg_prognosis_cohort"] = (out["AF_Date"].notna() & (out["AF_Date"] <= anchor)).astype("Int8")
    out["IHD_ecg_prognosis_cohort"] = (out["IHD_Date"].notna() & (out["IHD_Date"] <= anchor)).astype("Int8")

    out["AF_ecg_adverse_Date"] = first_after_anchor(out, AF_ADVERSE_COMPONENTS, anchor)
    out["IHD_ecg_adverse_Date"] = first_after_anchor(out, IHD_ADVERSE_COMPONENTS, anchor)
    out["AF_ecg_adverse_or_death_Date"] = out[["AF_ecg_adverse_Date", "Death_Date"]].min(axis=1)
    out["IHD_ecg_adverse_or_death_Date"] = out[["IHD_ecg_adverse_Date", "Death_Date"]].min(axis=1)

    death_censor = out["Death_Date"].max()
    cvd_censor = out[DATE_COLS[:-1] + ["AF_ecg_adverse_Date", "IHD_ecg_adverse_Date"]].max(axis=1).max()
    combined_censor = max(death_censor, cvd_censor)

    add_endpoint(out, "AF_ecg_prog_death", out["Death_Date"], anchor, death_censor, horizons)
    add_endpoint(out, "AF_ecg_prog_hf", out["HF_Date"], anchor, cvd_censor, horizons)
    add_endpoint(out, "AF_ecg_prog_stroke", out["STROKE_Date"], anchor, cvd_censor, horizons)
    add_endpoint(out, "AF_ecg_prog_adverse", out["AF_ecg_adverse_Date"], anchor, cvd_censor, horizons)
    add_endpoint(out, "AF_ecg_prog_adverse_or_death", out["AF_ecg_adverse_or_death_Date"], anchor, combined_censor, horizons)
    add_endpoint(out, "IHD_ecg_prog_death", out["Death_Date"], anchor, death_censor, horizons)
    add_endpoint(out, "IHD_ecg_prog_adverse", out["IHD_ecg_adverse_Date"], anchor, cvd_censor, horizons)
    add_endpoint(out, "IHD_ecg_prog_adverse_or_death", out["IHD_ecg_adverse_or_death_Date"], anchor, combined_censor, horizons)

    for prefix, cohort_col in [("AF_ecg_prog", "AF_ecg_prognosis_cohort"), ("IHD_ecg_prog", "IHD_ecg_prognosis_cohort")]:
        mask = out[cohort_col] != 1
        prog_cols = [c for c in out.columns if c.startswith(prefix)]
        out.loc[mask, prog_cols] = pd.NA

    summary = {
        "rows": int(len(out)),
        "ecg_rows": int(out["ECG_Date"].notna().sum()),
        "AF_ecg_prognosis_cohort_n": int(out["AF_ecg_prognosis_cohort"].sum()),
        "IHD_ecg_prognosis_cohort_n": int(out["IHD_ecg_prognosis_cohort"].sum()),
        "death_censor_date": str(death_censor.date()) if pd.notna(death_censor) else None,
        "cvd_censor_date_inferred": str(cvd_censor.date()) if pd.notna(cvd_censor) else None,
        "horizons_years": list(horizons),
        "AF_adverse_components": AF_ADVERSE_COMPONENTS,
        "AF_preferred_prognosis_endpoints": AF_PREFERRED_ENDPOINTS,
        "IHD_adverse_components": IHD_ADVERSE_COMPONENTS,
    }
    endpoints_by_prefix = {
        "AF_ecg_prog": ["death", "hf", "stroke", "adverse", "adverse_or_death"],
        "IHD_ecg_prog": ["death", "adverse", "adverse_or_death"],
    }
    for prefix, cohort_col in [("AF_ecg_prog", "AF_ecg_prognosis_cohort"), ("IHD_ecg_prog", "IHD_ecg_prognosis_cohort")]:
        cohort = out[cohort_col] == 1
        for endpoint in endpoints_by_prefix[prefix]:
            event_col = f"{prefix}_{endpoint}_event"
            time_col = f"{prefix}_{endpoint}_time_years"
            summary[f"{event_col}_n"] = int(out.loc[cohort, event_col].fillna(0).sum())
            summary[f"{time_col}_median"] = float(out.loc[cohort, time_col].median())
            for horizon in horizons:
                h_col = f"{prefix}_{endpoint}_{horizon}y"
                h_el = f"{h_col}_eligible"
                summary[f"{h_col}_positive"] = int(out.loc[cohort, h_col].fillna(0).sum())
                summary[f"{h_el}_n"] = int(out.loc[cohort, h_el].fillna(0).sum())
    return out, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AF/IHD ECG-anchor prognosis labels.")
    parser.add_argument("--out-dir", default=str(UKB_ALL))
    parser.add_argument("--horizons", nargs="+", type=int, default=list(DEFAULT_HORIZONS))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    horizons = tuple(sorted(set(args.horizons)))
    labels, summary = build_labels(horizons)
    labels.to_csv(out_dir / "ecg_af_ihd_prognosis_labels.csv", index=False)
    (out_dir / "ecg_af_ihd_prognosis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[ecg-prognosis-labels] wrote {out_dir / 'ecg_af_ihd_prognosis_labels.csv'}")


if __name__ == "__main__":
    main()
