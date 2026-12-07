#!/usr/bin/env python3
"""RF-CL missing-input sensitivity analysis in the Chengdu cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from evaluate_rfcl_sensitivity import (
    SYMPTOM_SCENARIOS,
    rfcl_probability,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELS = ROOT / "community_data_clean/community_clean_three_labels.csv"
DEFAULT_CLINICAL = ROOT / "community_data_clean/clinical_features.csv"
DEFAULT_SPEC = ROOT / "ecg-af-prognosis-AAAI-2027/configs/rfcl_spec.yaml"
DEFAULT_OUT = (
    ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/rfcl_sensitivity_chengdu"
)


def load_cohort(labels_path: Path, clinical_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    clinical = pd.read_csv(clinical_path).drop_duplicates("ecg_id")
    frame = labels.merge(clinical, on="ecg_id", how="left", validate="one_to_one")
    required = ["age", "sex", "smoking", "hypertension", "diabetes"]
    missing = frame[required].isna().sum()
    if missing.any():
        raise ValueError(f"Missing required proxy inputs: {missing[missing.gt(0)].to_dict()}")
    for column in ["sex", "smoking", "hypertension", "diabetes"]:
        invalid = sorted(set(frame[column].unique()) - {0, 1, 0.0, 1.0})
        if invalid:
            raise ValueError(f"Unexpected {column} values in labelled cohort: {invalid}")
    frame["age_at_ecg"] = frame["age"].astype(float)
    frame["sex_male"] = frame["sex"].astype(int)
    frame["smoking_current_only_proxy"] = frame["smoking"].astype(int)
    frame["hypertension_at_exam"] = frame["hypertension"].astype(int)
    frame["diabetes_at_exam"] = frame["diabetes"].astype(int)
    frame["known_risk_factor_count"] = frame[
        ["smoking_current_only_proxy", "hypertension_at_exam", "diabetes_at_exam"]
    ].sum(axis=1)
    return frame


def task_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "T1_prevalent": frame.assign(label=frame["prevalent_label"].astype(int)),
        "T2_incident_strict": frame[frame["prevalent_label"].eq(0)]
        .copy()
        .assign(label=lambda x: x["incident_label"].astype(int)),
    }


def balanced_task_frame(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    cases = frame[frame["label"].eq(1)].sort_values("ecg_id")
    controls = frame[frame["label"].eq(0)].sort_values("ecg_id")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(controls), size=len(cases), replace=False)
    return pd.concat([cases, controls.iloc[selected]], ignore_index=True)


def evaluate_scope(
    tasks: dict[str, pd.DataFrame],
    score_map: dict[str, pd.Series],
    n_bootstrap: int,
    seed: int,
) -> dict[str, dict]:
    output: dict[str, dict] = {}
    for task_index, (task, frame) in enumerate(tasks.items()):
        y = frame["label"].to_numpy(int)
        output[task] = {}
        for scenario_index, (scenario_id, scores) in enumerate(score_map.items()):
            score = frame["ecg_id"].map(scores).to_numpy(float)
            output[task][scenario_id] = fast_stratified_bootstrap_metric(
                y,
                score,
                n_bootstrap,
                seed + task_index * 1000 + scenario_index,
            )
    return output


def fast_stratified_bootstrap_metric(
    y: np.ndarray, score: np.ndarray, n_bootstrap: int, seed: int
) -> dict:
    """Exact stratified bootstrap using multinomial score-level counts."""
    levels, inverse = np.unique(score, return_inverse=True)
    n_levels = len(levels)
    positive_counts = np.bincount(inverse[y == 1], minlength=n_levels)
    negative_counts = np.bincount(inverse[y == 0], minlength=n_levels)
    n_positive = int(positive_counts.sum())
    n_negative = int(negative_counts.sum())
    rng = np.random.default_rng(seed)
    boot_positive = rng.multinomial(
        n_positive, positive_counts / n_positive, size=n_bootstrap
    )
    boot_negative = rng.multinomial(
        n_negative, negative_counts / n_negative, size=n_bootstrap
    )
    negative_below = np.cumsum(boot_negative, axis=1) - boot_negative
    boot_auc = (
        boot_positive * (negative_below + 0.5 * boot_negative)
    ).sum(axis=1) / (n_positive * n_negative)
    return {
        "n": int(len(y)),
        "positives": n_positive,
        "negatives": n_negative,
        "auroc": float(roc_auc_score(y, score)),
        "ci_95_low": float(np.quantile(boot_auc, 0.025)),
        "ci_95_high": float(np.quantile(boot_auc, 0.975)),
    }


def render_report(result: dict) -> str:
    lines = [
        "# Chengdu RF-CL clinical AUROC sensitivity analysis",
        "",
        "**Cohort: Chengdu community cohort (Xihanggang + Xiaojiahe), not UKB.**",
        "",
        "## Interpretation boundary",
        "",
        "Exact RF-CL is not computable. Symptom presentation, early-CAD family history, "
        "and diagnosis-level dyslipidaemia are unavailable. The cleaned smoking field "
        "identifies current smoking but no longer distinguishes past from never smoking. "
        "The results therefore apply the published formula under all 12 combinations of "
        "symptom score (0–1/2/3), family history (absent/present), and dyslipidaemia "
        "(absent/present). They are not exact RF-CL results.",
        "",
        "## Full-cohort scenario envelope",
        "",
        "| Task | N / positives | Minimum AUROC | Maximum AUROC |",
        "| --- | ---: | ---: | ---: |",
    ]
    for task, values in result["full_cohort_envelope"].items():
        lines.append(
            f'| {task} | {values["n"]} / {values["positives"]} | '
            f'{values["minimum_auroc"]:.3f} | {values["maximum_auroc"]:.3f} |'
        )
    lines.extend(
        [
            "",
            "## Deterministic 1:1 sample scenario envelope",
            "",
            "| Task | N / positives | Minimum AUROC | Maximum AUROC |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for task, values in result["balanced_sample_envelope"].items():
        lines.append(
            f'| {task} | {values["n"]} / {values["positives"]} | '
            f'{values["minimum_auroc"]:.3f} | {values["maximum_auroc"]:.3f} |'
        )
    reference = next(
        scenario
        for scenario in result["scenarios"]
        if scenario["id"] == "family_0_dyslip_0_symptom_0_1"
    )
    reference_t1 = reference["balanced_sample"]["T1_prevalent"]
    reference_t2 = reference["balanced_sample"]["T2_incident_strict"]
    lines.extend(
        [
            "",
            "For the `family history absent + dyslipidaemia absent + symptom score 0–1` "
            "reference scenario in the 1:1 sample, T1 AUROC is "
            f'{reference_t1["auroc"]:.3f} ({reference_t1["ci_95_low"]:.3f}–{reference_t1["ci_95_high"]:.3f}) '
            "and T2 AUROC is "
            f'{reference_t2["auroc"]:.3f} ({reference_t2["ci_95_low"]:.3f}–{reference_t2["ci_95_high"]:.3f}).',
        ]
    )
    lines.extend(
        [
            "",
            "## All scenarios: full cohort",
            "",
            "| Family history | Dyslipidaemia | Symptom score | T1 AUROC (95% CI) | T2 AUROC (95% CI) |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for scenario in result["scenarios"]:
        cells = []
        for task in ["T1_prevalent", "T2_incident_strict"]:
            value = scenario["full_cohort"][task]
            cells.append(
                f'{value["auroc"]:.3f} ({value["ci_95_low"]:.3f}–{value["ci_95_high"]:.3f})'
            )
        lines.append(
            f'| {scenario["family_history_assumption"]} | '
            f'{scenario["dyslipidaemia_assumption"]} | '
            f'{scenario["symptom_score_assumption"]} | {cells[0]} | {cells[1]} |'
        )
    lines.extend(
        [
            "",
            "The full cohort contains 5,038 participants (88 T1 positives); the T2 eligible "
            "cohort excludes prevalent IHD and contains 4,950 participants (33 positives). "
            "The deterministic 1:1 samples contain 88+88 for T1 and 33+33 for T2. There is "
            "no Chengdu T3 outcome. AUROC confidence intervals use stratified bootstrap with "
            f'{result["bootstrap"]["replicates"]:,} replicates.',
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--clinical", type=Path, default=DEFAULT_CLINICAL)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()

    with args.spec.open(encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    cohort = load_cohort(args.labels, args.clinical)
    full_tasks = task_frames(cohort)
    balanced_tasks = {
        task: balanced_task_frame(frame, args.seed + index + 1)
        for index, (task, frame) in enumerate(full_tasks.items())
    }

    score_map: dict[str, pd.Series] = {}
    scenario_metadata = []
    predictions = cohort[
        [
            "ecg_id",
            "community",
            "original_id",
            "prevalent_label",
            "incident_label",
            "age_at_ecg",
            "sex_male",
            "smoking_current_only_proxy",
            "hypertension_at_exam",
            "diabetes_at_exam",
            "known_risk_factor_count",
        ]
    ].copy()
    for family_history in [0, 1]:
        for dyslipidaemia in [0, 1]:
            formula_frame = cohort.copy()
            formula_frame["known_risk_factor_count"] += dyslipidaemia
            for symptom_name, (symptom_typical, symptom_non_anginal) in SYMPTOM_SCENARIOS.items():
                scenario_id = (
                    f"family_{family_history}_dyslip_{dyslipidaemia}_{symptom_name}"
                )
                score, raw_count, nb_rf = rfcl_probability(
                    formula_frame,
                    family_history,
                    symptom_typical,
                    symptom_non_anginal,
                    spec,
                )
                score_map[scenario_id] = pd.Series(score, index=cohort["ecg_id"])
                predictions[f"{scenario_id}_risk_count"] = raw_count
                predictions[f"{scenario_id}_nb_rf"] = nb_rf
                predictions[f"{scenario_id}_score"] = score
                scenario_metadata.append(
                    {
                        "id": scenario_id,
                        "family_history_assumption": "present" if family_history else "absent",
                        "dyslipidaemia_assumption": "present" if dyslipidaemia else "absent",
                        "symptom_score_assumption": symptom_name.removeprefix("symptom_").replace("_", "-"),
                    }
                )

    full_metrics = evaluate_scope(
        full_tasks, score_map, args.bootstrap, args.seed + 100
    )
    balanced_metrics = evaluate_scope(
        balanced_tasks, score_map, args.bootstrap, args.seed + 200
    )
    result = {
        "analysis_name": "chengdu_rfcl_published_formula_missing_input_sensitivity",
        "cohort": "Chengdu community cohort (Xihanggang + Xiaojiahe)",
        "exact_rfcl": {
            "computable": False,
            "auroc": None,
            "blocking_or_nonconforming_inputs": [
                "symptom_presentation_absent",
                "early_cad_family_history_absent",
                "diagnosis_level_dyslipidaemia_absent",
                "past_smoking_not_distinguishable_from_never_smoking",
            ],
        },
        "no_t3_reason": "No Chengdu IHD-to-5-year-death outcome is available.",
        "bootstrap": {"replicates": args.bootstrap, "seed": args.seed, "stratified": True},
        "balanced_sampling": {
            "method": "all positives plus equal number of randomly selected controls",
            "base_seed": args.seed,
            "outcome_used_only_to_define_case-control strata": True,
        },
        "scenarios": [],
    }
    for metadata in scenario_metadata:
        scenario_id = metadata["id"]
        result["scenarios"].append(
            {
                **metadata,
                "is_exact_rfcl": False,
                "full_cohort": {
                    task: full_metrics[task][scenario_id] for task in full_tasks
                },
                "balanced_sample": {
                    task: balanced_metrics[task][scenario_id] for task in balanced_tasks
                },
            }
        )

    for scope_name, tasks, metrics in [
        ("full_cohort_envelope", full_tasks, full_metrics),
        ("balanced_sample_envelope", balanced_tasks, balanced_metrics),
    ]:
        result[scope_name] = {}
        for task, frame in tasks.items():
            values = [metrics[task][scenario["id"]]["auroc"] for scenario in scenario_metadata]
            result[scope_name][task] = {
                "n": int(len(frame)),
                "positives": int(frame["label"].sum()),
                "minimum_auroc": float(min(values)),
                "maximum_auroc": float(max(values)),
            }

    balanced_manifest = pd.concat(
        [
            frame[["ecg_id", "label"]].assign(task=task, sampling_seed=args.seed + index + 1)
            for index, (task, frame) in enumerate(balanced_tasks.items())
        ],
        ignore_index=True,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out_dir / "predictions_full_cohort.csv", index=False)
    balanced_manifest.to_csv(args.out_dir / "balanced_sample.csv", index=False)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text(render_report(result), encoding="utf-8")
    print(render_report(result))


if __name__ == "__main__":
    main()
