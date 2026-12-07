#!/usr/bin/env python3
"""Build UKB prognosis labels with time-to-event columns.

Outputs:
  ukb_all/prognosis_labels_by_eid.csv
  ukb_all/prognosis_label_summary.json

The table is intentionally label-only. Merge it onto the existing clinical
feature manifests by `eid` when training survival or horizon classifiers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
UKB_ALL = ROOT / "ukb_all"
FIRST_OCC = ROOT / "ukb_clinical_row" / "ukb_疾病事件整理" / "first occurrences"

DAYS_PER_YEAR = 365.25
DEFAULT_HORIZONS = (1, 5, 10)

I0_9_FIELDS = {
    "AF": ["p131350"],
    "IHD": ["p131296", "p131298", "p131300", "p131302", "p131304", "p131306"],
    "MI": ["p131298", "p131300"],
    "HF": ["p131354"],
    "STROKE": ["p131360", "p131362", "p131364", "p131366", "p131368"],
    "CARDIAC_ARREST": ["p131346"],
}

COMPOSITES = {
    "cardiac_adverse": ["IHD", "MI", "HF", "AF", "STROKE", "CARDIAC_ARREST"],
    "hard_cardiac_adverse": ["MI", "HF", "STROKE", "CARDIAC_ARREST"],
}


def read_csv_any(path: Path, **kwargs) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "gbk", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, **kwargs)


def min_date(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return pd.Series(pd.NaT, index=df.index)
    dates = df[existing].apply(pd.to_datetime, errors="coerce")
    return dates.min(axis=1)


def years_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later - earlier).dt.days / DAYS_PER_YEAR


def add_survival_endpoint(
    out: pd.DataFrame,
    name: str,
    event_date: pd.Series,
    anchor_col: str,
    censor_date: pd.Timestamp,
    horizons: tuple[int, ...],
) -> None:
    anchor = pd.to_datetime(out[anchor_col], errors="coerce")
    event_date = pd.to_datetime(event_date, errors="coerce")

    valid_anchor = anchor.notna()
    prior = valid_anchor & event_date.notna() & (event_date <= anchor)
    future_event = valid_anchor & event_date.notna() & (event_date > anchor)
    censor = pd.Series(censor_date, index=out.index)
    observed_or_censor = event_date.where(future_event, censor)
    time_years = years_between(observed_or_censor, anchor)
    time_years = time_years.where(valid_anchor & (time_years >= 0))

    prefix = f"{name}_from_{anchor_col.replace('_Date', '').lower()}"
    out[f"{prefix}_event"] = future_event.astype("Int8")
    out[f"{prefix}_time_years"] = time_years
    out[f"{prefix}_prior"] = prior.astype("Int8")
    out[f"{prefix}_eligible_incident"] = (valid_anchor & ~prior).astype("Int8")

    for horizon in horizons:
        within = future_event & (time_years <= horizon)
        eligible = valid_anchor & ~prior & time_years.notna() & (time_years >= horizon)
        # Event before horizon is also eligible/observed for binary horizon tasks.
        eligible = eligible | within
        out[f"{prefix}_{horizon}y"] = within.astype("Int8")
        out[f"{prefix}_{horizon}y_eligible"] = eligible.astype("Int8")


def build_labels(horizons: tuple[int, ...]) -> tuple[pd.DataFrame, dict]:
    base = read_csv_any(UKB_ALL / "event_outcomes_by_eid.csv")
    base["eid"] = pd.to_numeric(base["eid"], errors="coerce").astype("Int64")
    for col in ("UKB_Assessment_Date", "ECG_Date", "Death_Date"):
        base[col] = pd.to_datetime(base[col], errors="coerce")

    circ = read_csv_any(FIRST_OCC / "I0-9_循环系统.csv")
    circ["eid"] = pd.to_numeric(circ["eid"], errors="coerce").astype("Int64")
    circ = circ[circ["eid"].notna()].copy()
    circ = circ.drop_duplicates("eid", keep="first")

    event_dates = pd.DataFrame({"eid": circ["eid"]})
    for name, fields in I0_9_FIELDS.items():
        event_dates[f"{name}_Date"] = min_date(circ, fields)

    out = base[["eid", "UKB_Assessment_Date", "ECG_Date", "Death_Date"]].merge(
        event_dates, on="eid", how="left"
    )
    out = out.rename(columns={"UKB_Assessment_Date": "Baseline_Date"})

    for name, components in COMPOSITES.items():
        cols = [f"{c}_Date" for c in components if f"{c}_Date" in out.columns]
        out[f"{name}_Date"] = out[cols].min(axis=1)

    death_censor = pd.to_datetime(out["Death_Date"], errors="coerce").max()
    cvd_date_cols = [c for c in out.columns if c.endswith("_Date") and c != "Death_Date"]
    cvd_censor = out[cvd_date_cols].max(axis=1).max()
    censor_dates = {
        "all_cause_death": death_censor,
        "default_cvd": max(death_censor, cvd_censor),
    }

    label_df = out[["eid", "Baseline_Date", "ECG_Date"]].copy()
    label_df["Death_Date"] = out["Death_Date"]
    add_survival_endpoint(
        label_df,
        "all_cause_death",
        out["Death_Date"],
        "Baseline_Date",
        censor_dates["all_cause_death"],
        horizons,
    )
    add_survival_endpoint(
        label_df,
        "all_cause_death",
        out["Death_Date"],
        "ECG_Date",
        censor_dates["all_cause_death"],
        horizons,
    )

    for endpoint in [*I0_9_FIELDS.keys(), *COMPOSITES.keys()]:
        date_col = f"{endpoint}_Date"
        label_df[date_col] = out[date_col]
        add_survival_endpoint(
            label_df,
            endpoint,
            out[date_col],
            "Baseline_Date",
            censor_dates["default_cvd"],
            horizons,
        )
        add_survival_endpoint(
            label_df,
            endpoint,
            out[date_col],
            "ECG_Date",
            censor_dates["default_cvd"],
            horizons,
        )

    summary = {
        "rows": int(len(label_df)),
        "baseline_rows": int(label_df["Baseline_Date"].notna().sum()),
        "ecg_rows": int(label_df["ECG_Date"].notna().sum()),
        "death_censor_date": str(death_censor.date()) if pd.notna(death_censor) else None,
        "cvd_censor_date_inferred": str(cvd_censor.date()) if pd.notna(cvd_censor) else None,
        "horizons_years": list(horizons),
    }
    for endpoint in ["all_cause_death", *I0_9_FIELDS.keys(), *COMPOSITES.keys()]:
        for anchor in ("baseline", "ecg"):
            event_col = f"{endpoint}_from_{anchor}_event"
            prior_col = f"{endpoint}_from_{anchor}_prior"
            eligible_col = f"{endpoint}_from_{anchor}_eligible_incident"
            if event_col in label_df:
                summary[f"{event_col}_n"] = int(label_df[event_col].fillna(0).sum())
                summary[f"{prior_col}_n"] = int(label_df[prior_col].fillna(0).sum())
                summary[f"{eligible_col}_n"] = int(label_df[eligible_col].fillna(0).sum())
                for horizon in horizons:
                    h_col = f"{endpoint}_from_{anchor}_{horizon}y"
                    h_el = f"{h_col}_eligible"
                    summary[f"{h_col}_positive"] = int(label_df[h_col].fillna(0).sum())
                    summary[f"{h_el}_n"] = int(label_df[h_el].fillna(0).sum())
    return label_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UKB prognosis time-to-event labels.")
    parser.add_argument("--out-dir", default=str(UKB_ALL))
    parser.add_argument("--horizons", nargs="+", type=int, default=list(DEFAULT_HORIZONS))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    horizons = tuple(sorted(set(args.horizons)))
    labels, summary = build_labels(horizons)
    labels.to_csv(out_dir / "prognosis_labels_by_eid.csv", index=False)
    (out_dir / "prognosis_label_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[prognosis] wrote {out_dir / 'prognosis_labels_by_eid.csv'}")


if __name__ == "__main__":
    main()
