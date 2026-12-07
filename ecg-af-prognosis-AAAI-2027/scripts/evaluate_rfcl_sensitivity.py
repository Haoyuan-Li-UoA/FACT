#!/usr/bin/env python3
"""Evaluate published RF-CL formula under explicit missing-input scenarios.

This is not an exact RF-CL evaluation: symptom presentation and early-CAD
family history are unavailable in the locked UKB clean table. The script keeps
those limitations visible by evaluating every combination of a constant
symptom band (0-1, 2, or 3) and family-history state (absent or present).
"""
from __future__ import annotations

import argparse
import calendar
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE = (
    ROOT
    / "ecg-af-prognosis-AAAI-2027/experiments/data"
    / "vlm_balanced_three_task_sample_long.csv"
)
DEFAULT_CLINICAL = ROOT / "ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv"
DEFAULT_DISEASE_DATES = (
    ROOT
    / "ukb_clinical_row"
    / "ukb_ICD-9 10编码-提取高血压 糖尿病 高脂血症 IHD信息"
    / "ukb_四个疾病合并代码"
    / "ICD9_ICD10_detailed.csv"
)
DEFAULT_ICD10 = (
    ROOT
    / "ukb_clinical_row"
    / "ukb_ICD-9 10编码-提取高血压 糖尿病 高脂血症 IHD信息"
    / "ICD10.csv"
)
DEFAULT_SPEC = ROOT / "ecg-af-prognosis-AAAI-2027/configs/rfcl_spec.yaml"
DEFAULT_OUT = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/rfcl_sensitivity"


SYMPTOM_SCENARIOS = {
    "symptom_0_1": (0, 1),
    "symptom_2": (0, 0),
    "symptom_3": (1, 0),
}


def earliest_dates(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    work = frame[["eid", *columns]].copy()
    for column in columns:
        work[column] = pd.to_datetime(work[column], errors="coerce")
    return work.groupby("eid", as_index=False)[columns].min()


def extract_e78_dates(path: Path, target_eids: set[int]) -> pd.DataFrame:
    """Recover earliest E78.* date by pairing UKB 41270 and 41280 arrays."""
    found: dict[int, pd.Timestamp] = {}
    for chunk in pd.read_csv(path, chunksize=5000, low_memory=False):
        chunk = chunk[chunk["eid"].isin(target_eids)]
        date_columns = [c for c in chunk.columns if c.startswith("p41280_a")]
        for _, row in chunk.iterrows():
            if pd.isna(row["p41270"]):
                continue
            codes = str(row["p41270"]).split("|")
            dates = row[date_columns].tolist()
            candidates = []
            for code_description, raw_date in zip(codes, dates):
                code = code_description.split(" ", 1)[0]
                if code.startswith("E78") and pd.notna(raw_date):
                    date = pd.to_datetime(raw_date, errors="coerce")
                    if pd.notna(date):
                        candidates.append(date)
            if candidates:
                eid = int(row["eid"])
                date = min(candidates)
                found[eid] = min(found.get(eid, date), date)
    return pd.DataFrame(
        {"eid": list(found), "dyslipidaemia_date": list(found.values())}
    )


def build_analysis_frame(
    sample_path: Path,
    clinical_path: Path,
    disease_dates_path: Path,
    icd10_path: Path,
) -> pd.DataFrame:
    sample = pd.read_csv(sample_path)
    clinical = pd.read_csv(
        clinical_path,
        usecols=[
            "eid",
            "ECG_Date",
            "year_of_birth",
            "month_of_birth",
            "sex",
            "smoking",
        ],
    ).drop_duplicates("eid")
    disease_dates = earliest_dates(
        pd.read_csv(disease_dates_path), ["High_Blood_Pressure", "Diabetes"]
    ).rename(
        columns={
            "High_Blood_Pressure": "hypertension_date",
            "Diabetes": "diabetes_date",
        }
    )
    dyslipidaemia = extract_e78_dates(icd10_path, set(sample["eid"].astype(int)))

    frame = sample.merge(clinical, on="eid", how="left", validate="many_to_one")
    frame = frame.merge(disease_dates, on="eid", how="left", validate="many_to_one")
    frame = frame.merge(dyslipidaemia, on="eid", how="left", validate="many_to_one")

    required = ["ECG_Date", "year_of_birth", "month_of_birth", "sex", "smoking"]
    missing = frame[required].isna().sum()
    if missing.any():
        raise ValueError(f"Missing required clean inputs: {missing[missing.gt(0)].to_dict()}")

    frame["ECG_Date"] = pd.to_datetime(frame["ECG_Date"], errors="raise")
    birth_month = frame["month_of_birth"].map(
        {name: number for number, name in enumerate(calendar.month_name) if name}
    )
    if birth_month.isna().any():
        raise ValueError("Unrecognized month_of_birth values")
    frame["age_at_ecg"] = (
        frame["ECG_Date"].dt.year
        - frame["year_of_birth"]
        - (frame["ECG_Date"].dt.month < birth_month).astype(int)
    )
    frame["sex_male"] = frame["sex"].astype(int)
    frame["smoking_current_or_past"] = frame["smoking"].gt(0).astype(int)

    for date_column, output_column in [
        ("hypertension_date", "hypertension_before_ecg"),
        ("diabetes_date", "diabetes_before_ecg"),
        ("dyslipidaemia_date", "dyslipidaemia_before_ecg"),
    ]:
        frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
        frame[output_column] = (
            frame[date_column].notna()
            & frame[date_column].le(frame["ECG_Date"])
        ).astype(int)

    frame["known_risk_factor_count"] = frame[
        [
            "smoking_current_or_past",
            "hypertension_before_ecg",
            "diabetes_before_ecg",
            "dyslipidaemia_before_ecg",
        ]
    ].sum(axis=1)
    return frame


def rfcl_probability(
    frame: pd.DataFrame,
    family_history: int,
    symptom_typical: int,
    symptom_non_anginal: int,
    spec: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_count = frame["known_risk_factor_count"].to_numpy() + family_history
    nb_rf = np.select([raw_count <= 1, raw_count <= 3], [1, 2], default=3)

    coefficients = spec["original_formula"]["coefficients"]
    main = coefficients["main_effects"]
    interactions = coefficients["interactions"]
    age = frame["age_at_ecg"].to_numpy(float)
    sex = frame["sex_male"].to_numpy(float)
    z = (
        coefficients["intercept"]
        + main["sex_male"] * sex
        + main["age_years"] * age
        + main["symptom_typical"] * symptom_typical
        + main["symptom_non_anginal"] * symptom_non_anginal
        + main["nb_rf"] * nb_rf
        + interactions["age_years_x_symptom_typical"] * age * symptom_typical
        + interactions["age_years_x_nb_rf"] * age * nb_rf
        + interactions["symptom_typical_x_nb_rf"] * symptom_typical * nb_rf
        + interactions["sex_male_x_nb_rf"] * sex * nb_rf
    )
    return 1.0 / (1.0 + np.exp(-z)), raw_count, nb_rf


def bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    return [
        np.concatenate(
            [
                rng.choice(positive, size=len(positive), replace=True),
                rng.choice(negative, size=len(negative), replace=True),
            ]
        )
        for _ in range(n_boot)
    ]


def metric(y: np.ndarray, score: np.ndarray, draws: list[np.ndarray]) -> dict:
    boot = np.asarray([roc_auc_score(y[index], score[index]) for index in draws])
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "auroc": float(roc_auc_score(y, score)),
        "ci_95_low": float(np.quantile(boot, 0.025)),
        "ci_95_high": float(np.quantile(boot, 0.975)),
    }


def render_report(result: dict) -> str:
    lines = [
        "# RF-CL clinical AUROC sensitivity analysis",
        "",
        "**Cohort: UK Biobank (UKB), not Chengdu.**",
        "",
        "## Interpretation boundary",
        "",
        "Exact published RF-CL is **not computable** because symptom presentation and "
        "early-CAD family history are absent. The values below apply the published RF-CL "
        "formula under all six fixed missing-input scenarios; they must not be labelled "
        "as exact RF-CL results.",
        "",
        "Hypertension and diabetes were counted only when their earliest recorded diagnosis "
        "preceded the ECG. Dyslipidaemia was reconstructed from pre-ECG ICD-10 E78.* records. "
        "Smoking counts current or past smoking. Age was reconstructed at the ECG date.",
        "",
        "## Results",
        "",
        "| Family-history assumption | Symptom-score assumption | T1 prevalent AUROC (95% CI) | T2 incident AUROC (95% CI) | T3 IHD→death AUROC (95% CI) |",
        "| --- | --- | --- | --- | --- |",
    ]
    task_order = ["T1_prevalent", "T2_incident_strict", "T3_IHD_death_5y"]
    for scenario in result["scenarios"]:
        cells = []
        for task in task_order:
            value = scenario["tasks"][task]
            cells.append(
                f'{value["auroc"]:.3f} ({value["ci_95_low"]:.3f}–{value["ci_95_high"]:.3f}), n={value["n"]}'
            )
        lines.append(
            f'| {scenario["family_history_assumption"]} | '
            f'{scenario["symptom_score_assumption"]} | '
            + " | ".join(cells)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Scenario envelope",
            "",
            "| Task | Minimum AUROC | Maximum AUROC | Clinical interpretation |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    interpretations = {
        "T1_prevalent": "Closest to RF-CL intended diagnostic role, but UKB is an off-label population sample.",
        "T2_incident_strict": "Off-label endpoint: RF-CL does not predict 5-year incident IHD.",
        "T3_IHD_death_5y": "Off-label population and endpoint; very small n, descriptive only.",
    }
    for task in task_order:
        envelope = result["scenario_envelope"][task]
        lines.append(
            f'| {task} | {envelope["minimum_auroc"]:.3f} | '
            f'{envelope["maximum_auroc"]:.3f} | {interpretations[task]} |'
        )
    lines.extend(
        [
            "",
            "AUROC is estimable under 1:1 case-control sampling; AUPRC and calibration are "
            "not transported from this sample. Confidence intervals use stratified bootstrap "
            f'with {result["bootstrap"]["replicates"]:,} replicates.',
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--clinical", type=Path, default=DEFAULT_CLINICAL)
    parser.add_argument("--disease-dates", type=Path, default=DEFAULT_DISEASE_DATES)
    parser.add_argument("--icd10", type=Path, default=DEFAULT_ICD10)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()

    with args.spec.open(encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    frame = build_analysis_frame(
        args.sample, args.clinical, args.disease_dates, args.icd10
    )
    task_names = frame["task"].drop_duplicates().tolist()
    draws = {}
    for task_index, task in enumerate(task_names):
        y = frame.loc[frame["task"].eq(task), "label"].to_numpy(int)
        draws[task] = bootstrap_indices(y, args.bootstrap, args.seed + task_index)

    result = {
        "analysis_name": "rfcl_published_formula_missing_input_sensitivity",
        "exact_rfcl": {
            "computable": False,
            "auroc": None,
            "blocking_inputs": [
                "symptom_presentation",
                "family_history_of_early_cad",
            ],
        },
        "sample": {
            "path": str(args.sample),
            "case_control_ratio": "1:1 within each task",
            "rows": int(len(frame)),
            "unique_eids": int(frame["eid"].nunique()),
        },
        "known_input_reconstruction": {
            "age": "year/month of birth to ECG date",
            "sex": "UKB clean binary sex",
            "smoking": "UKB clean; current or past counted present",
            "hypertension": "earliest ICD9/10 diagnosis <= ECG date",
            "diabetes": "earliest ICD9/10 diagnosis <= ECG date",
            "dyslipidaemia": "earliest ICD10 E78.* diagnosis <= ECG date",
        },
        "bootstrap": {"replicates": args.bootstrap, "seed": args.seed, "stratified": True},
        "scenarios": [],
    }

    prediction_columns = [
        "eid",
        "task",
        "label",
        "sampling_seed",
        "ECG_Date",
        "age_at_ecg",
        "sex_male",
        "smoking_current_or_past",
        "hypertension_before_ecg",
        "diabetes_before_ecg",
        "dyslipidaemia_before_ecg",
        "known_risk_factor_count",
    ]
    predictions = frame[prediction_columns].copy()
    for family_history in [0, 1]:
        for symptom_name, (symptom_typical, symptom_non_anginal) in SYMPTOM_SCENARIOS.items():
            scenario_id = f"family_{family_history}_{symptom_name}"
            score, raw_count, nb_rf = rfcl_probability(
                frame,
                family_history,
                symptom_typical,
                symptom_non_anginal,
                spec,
            )
            predictions[f"{scenario_id}_risk_count"] = raw_count
            predictions[f"{scenario_id}_nb_rf"] = nb_rf
            predictions[f"{scenario_id}_score"] = score
            scenario = {
                "id": scenario_id,
                "family_history_assumption": "present" if family_history else "absent",
                "symptom_score_assumption": symptom_name.removeprefix("symptom_").replace("_", "-"),
                "is_exact_rfcl": False,
                "tasks": {},
            }
            for task in task_names:
                mask = frame["task"].eq(task).to_numpy()
                scenario["tasks"][task] = metric(
                    frame.loc[mask, "label"].to_numpy(int), score[mask], draws[task]
                )
            result["scenarios"].append(scenario)

    result["scenario_envelope"] = {}
    for task in task_names:
        values = [scenario["tasks"][task]["auroc"] for scenario in result["scenarios"]]
        result["scenario_envelope"][task] = {
            "minimum_auroc": float(min(values)),
            "maximum_auroc": float(max(values)),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out_dir / "predictions.csv", index=False)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text(render_report(result), encoding="utf-8")
    print(render_report(result))


if __name__ == "__main__":
    main()
