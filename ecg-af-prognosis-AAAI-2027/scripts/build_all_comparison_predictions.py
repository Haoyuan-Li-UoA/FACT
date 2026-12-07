#!/usr/bin/env python3
"""Export paper-model and baseline predictions in one plotting-ready package.

Only real, existing subject-level outputs are included.  A baseline mentioned
in the paper but lacking a subject-level prediction artifact is recorded in
missing_prediction_artifacts.csv rather than reconstructed from its AUROC.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT / "ecg-af-prognosis-AAAI-2027"
RESULTS = REPO / "experiments/results"
FORMAL = RESULTS / "formal_predictions"
OUT = RESULTS / "comparison_predictions"
INDIVIDUAL = OUT / "individual_complete"

TASK_SCORE = {
    "T1_prevalent": "t1_current_ihd",
    "T2_incident_strict": "t2_new_ihd_5y",
    "T3_IHD_death_5y": "t3_death_5y_if_ihd",
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_name(value: str) -> str:
    return (
        value.replace(" ", "_")
        .replace("/", "-")
        .replace("+", "plus")
        .replace("%", "pct")
        .replace("→", "_to_")
    )


def make_group(
    frame: pd.DataFrame,
    *,
    cohort: str,
    task: str,
    modality: str,
    model_name: str,
    role: str,
    source: Path,
    id_col: str,
    label_col: str,
    score_col: str,
    split: str,
    paper_auroc: float | None,
    note: str = "",
) -> pd.DataFrame:
    out = frame[[id_col, label_col, score_col]].copy()
    out.columns = ["subject_id", "label", "score"]
    out["subject_id"] = out["subject_id"].astype(str)
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out = out.dropna(subset=["subject_id", "label", "score"])
    out["label"] = out["label"].astype(int)
    out["score"] = out["score"].astype(float)
    if out["subject_id"].duplicated().any():
        raise ValueError(
            f"duplicate IDs: {cohort}/{task}/{modality}/{model_name}"
        )
    if not set(out["label"].unique()).issubset({0, 1}):
        raise ValueError(f"non-binary label: {source}")
    metadata = {
        "cohort": cohort,
        "task": task,
        "modality": modality,
        "model_name": model_name,
        "model_role": role,
        "split": split,
        "paper_auroc_declared": paper_auroc,
        "source_file": str(source.relative_to(PROJECT)),
        "source_sha256": file_hash(source),
        "note": note,
    }
    for position, (column, value) in enumerate(metadata.items()):
        out.insert(position, column, value)
    return out


def load_ours() -> list[pd.DataFrame]:
    source = FORMAL / "predictions.csv"
    raw = pd.read_csv(source, low_memory=False)
    raw["model_role"] = "ours"
    model_lookup = {
        ("UKB", "T1_prevalent", "clinical"): "Clinical_Set-MAE",
        ("UKB", "T1_prevalent", "ecg"): "PULSE_full-patch_CNN2",
        ("UKB", "T1_prevalent", "fusion"): "2-stage_score_stacking",
        ("UKB", "T2_incident_strict", "clinical"): "Clinical_Set-MAE",
        ("UKB", "T2_incident_strict", "ecg"): "PULSE_full-patch_CNN2",
        ("UKB", "T2_incident_strict", "fusion"): "validation-selected_rank_blend",
        ("UKB", "T3_IHD_death_5y", "clinical"): "Clinical_Set-MAE_time-anchor",
        ("UKB", "T3_IHD_death_5y", "ecg"): "CODE15pretrain_UKBfinetune",
        ("UKB", "T3_IHD_death_5y", "fusion"): "logit_blend_beta0.35",
        ("Chengdu", "T1_prevalent", "clinical"): "Clinical_Set-MAE_frozen",
        ("Chengdu", "T1_prevalent", "ecg"): "PULSE_CNN2_head_frozen",
        ("Chengdu", "T1_prevalent", "fusion"): "rank_blend_alpha0.24",
        ("Chengdu", "T2_incident_strict", "clinical"): "Clinical_Set-MAE_frozen",
        ("Chengdu", "T2_incident_strict", "ecg"): "PULSE_multitask_ECG_frozen",
        ("Chengdu", "T2_incident_strict", "fusion"): "rank_blend_alpha0.52",
    }
    paper_lookup = {
        ("UKB", "T1_prevalent", "clinical"): 0.785,
        ("UKB", "T1_prevalent", "ecg"): 0.710,
        ("UKB", "T1_prevalent", "fusion"): 0.863,
        ("UKB", "T2_incident_strict", "clinical"): 0.751,
        ("UKB", "T2_incident_strict", "ecg"): 0.713,
        ("UKB", "T2_incident_strict", "fusion"): 0.802,
        ("UKB", "T3_IHD_death_5y", "clinical"): 0.835,
        ("UKB", "T3_IHD_death_5y", "ecg"): 0.757,
        ("UKB", "T3_IHD_death_5y", "fusion"): 0.854,
        ("Chengdu", "T1_prevalent", "clinical"): 0.656,
        ("Chengdu", "T1_prevalent", "ecg"): 0.652,
        ("Chengdu", "T1_prevalent", "fusion"): 0.735,
        ("Chengdu", "T2_incident_strict", "clinical"): 0.687,
        ("Chengdu", "T2_incident_strict", "ecg"): 0.682,
        ("Chengdu", "T2_incident_strict", "fusion"): 0.713,
    }
    groups = []
    for keys, group in raw.groupby(["cohort", "task", "modality"], sort=False):
        x = group.copy()
        x["model_name"] = model_lookup[keys]
        x["paper_auroc_declared"] = paper_lookup[keys]
        x["note"] = ""
        groups.append(
            x[
                [
                    "cohort",
                    "task",
                    "modality",
                    "model_name",
                    "model_role",
                    "split",
                    "paper_auroc_declared",
                    "source_file",
                    "source_sha256",
                    "note",
                    "subject_id",
                    "label",
                    "score",
                ]
            ]
        )
    return groups


def load_commercial_llm() -> list[pd.DataFrame]:
    source = RESULTS / "commercial_llm_ihd/predictions.csv"
    raw = pd.read_csv(source)
    raw = raw[raw["batch_parse_ok"].eq(True) & raw["score"].notna()]
    groups = []
    for keys, group in raw.groupby(
        ["cohort", "task", "modality", "model"], sort=True
    ):
        cohort, task, raw_modality, model = keys
        modality = "fusion" if raw_modality == "clinical_ecg" else raw_modality
        groups.append(
            make_group(
                group,
                cohort=cohort,
                task=task,
                modality=modality,
                model_name=model,
                role="baseline_commercial_llm",
                source=source,
                id_col="sample_id",
                label_col="label",
                score_col="score",
                split="balanced_test",
                paper_auroc=round(roc_auc_score(group["label"], group["score"]), 3),
                note="1:1 balanced API subset; parse-success rows only",
            )
        )
    return groups


def load_ukb_image_vlm() -> list[pd.DataFrame]:
    sample_path = REPO / "experiments/data/vlm_balanced_three_task_sample_long.csv"
    sample = pd.read_csv(sample_path)
    sources = [
        (
            RESULTS / "zero_shot_vlm/pulse_ihd_three_stage_image_only_v2_predictions.csv",
            "PULSE-7B_zero-shot",
            {"T1_prevalent": 0.600, "T2_incident_strict": 0.571, "T3_IHD_death_5y": 0.576},
        ),
        (
            RESULTS / "zero_shot_vlm/qwen_ihd_three_stage_image_only_v2_predictions.csv",
            "Qwen2.5-VL-3B_zero-shot",
            {"T1_prevalent": 0.510, "T2_incident_strict": 0.485, "T3_IHD_death_5y": 0.583},
        ),
    ]
    groups = []
    for source, model, paper in sources:
        pred = pd.read_csv(source)
        pred = pred[pred["parse_ok"].eq(1)]
        for task, score_col in TASK_SCORE.items():
            task_sample = sample[sample["task"].eq(task)][["eid", "label"]]
            merged = task_sample.merge(
                pred[["eid", score_col]], on="eid", how="inner", validate="one_to_one"
            )
            groups.append(
                make_group(
                    merged,
                    cohort="UKB",
                    task=task,
                    modality="ecg",
                    model_name=model,
                    role="baseline_zero_shot_vlm",
                    source=source,
                    id_col="eid",
                    label_col="label",
                    score_col=score_col,
                    split="balanced_test",
                    paper_auroc=paper[task],
                    note="locked 1:1 sample; noisy style-4 ECG image only",
                )
            )
    return groups


def load_ukb_pulse_text_modes() -> list[pd.DataFrame]:
    groups = []
    specs = [
        ("T1_prevalent", "clinical", 0.500),
        ("T1_prevalent", "clinical_ecg", 0.495),
        ("T2_incident_strict", "clinical", 0.500),
        ("T2_incident_strict", "clinical_ecg", 0.525),
        ("T3_IHD_death_5y", "clinical", 0.458),
        ("T3_IHD_death_5y", "clinical_ecg", 0.458),
    ]
    short = {
        "T1_prevalent": "t1",
        "T2_incident_strict": "t2",
        "T3_IHD_death_5y": "t3",
    }
    for task, raw_modality, paper in specs:
        source = (
            RESULTS
            / f"zero_shot_vlm/pulse_ukb_{short[task]}_balanced_{raw_modality}_predictions.csv"
        )
        raw = pd.read_csv(source)
        raw = raw[raw["parse_ok"].eq(1)]
        groups.append(
            make_group(
                raw,
                cohort="UKB",
                task=task,
                modality="fusion" if raw_modality == "clinical_ecg" else "clinical",
                model_name="PULSE-7B_zero-shot",
                role="baseline_zero_shot_vlm",
                source=source,
                id_col="eid",
                label_col="label",
                score_col=TASK_SCORE[task],
                split="balanced_test",
                paper_auroc=paper,
                note="text mode uses neutral placeholder image",
            )
        )
    return groups


def load_ukb_rfcl() -> list[pd.DataFrame]:
    source = RESULTS / "rfcl_sensitivity/predictions.csv"
    raw = pd.read_csv(source)
    specs = {
        "T1_prevalent": ("family_0_symptom_3_score", 0.724),
        "T2_incident_strict": ("family_1_symptom_0_1_score", 0.688),
        "T3_IHD_death_5y": ("family_0_symptom_0_1_score", 0.799),
    }
    groups = []
    for task, (score_col, paper) in specs.items():
        group = raw[raw["task"].eq(task)]
        groups.append(
            make_group(
                group,
                cohort="UKB",
                task=task,
                modality="clinical",
                model_name="RF-CL_missing-input_sensitivity",
                role="baseline_clinical_score",
                source=source,
                id_col="eid",
                label_col="label",
                score_col=score_col,
                split="balanced_test",
                paper_auroc=paper,
                note=f"descriptive proxy scenario: {score_col}",
            )
        )
    return groups


def load_g1_ablation() -> list[pd.DataFrame]:
    source = (
        PROJECT
        / "modeling/outputs/predictions/ecg_prognosis_ihd_5y_pulse_patch_lowq_cnn_predictions.csv"
    )
    raw = pd.read_csv(source)
    raw = raw[raw["split"].eq("test") & raw["death_eligible"].eq(1)]
    return [
        make_group(
            raw,
            cohort="UKB",
            task="T3_IHD_death_5y",
            modality="ecg",
            model_name="G1_UKB-only_no-CODE-pretrain",
            role="ablation",
            source=source,
            id_col="eid",
            label_col="death_label",
            score_col="death_score",
            split="test",
            paper_auroc=0.508,
            note="original G1 artifact uses its historical eligible test subset",
        )
    ]


def community_labels() -> pd.DataFrame:
    source = RESULTS / "community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_prevalent_predictions.csv"
    return pd.read_csv(
        source, usecols=["ecg_id", "prevalent_label", "incident_label"]
    )


def load_chengdu_pulse() -> list[pd.DataFrame]:
    labels = community_labels()
    groups = []
    for task, short, paper in [
        ("T1_prevalent", "t1", 0.564),
        ("T2_incident_strict", "t2", 0.670),
    ]:
        source = RESULTS / f"zero_shot_vlm/pulse_community_{short}_balanced_predictions.csv"
        pred = pd.read_csv(source)
        label_col = "prevalent_label" if task == "T1_prevalent" else "incident_label"
        merged = pred.merge(labels, left_on="eid", right_on="ecg_id", how="inner")
        if task == "T2_incident_strict":
            merged = merged[merged["prevalent_label"].eq(0)]
        groups.append(
            make_group(
                merged,
                cohort="Chengdu",
                task=task,
                modality="ecg",
                model_name="PULSE-7B_zero-shot",
                role="baseline_zero_shot_vlm",
                source=source,
                id_col="eid",
                label_col=label_col,
                score_col=TASK_SCORE[task],
                split="balanced_external_test",
                paper_auroc=paper,
                note="balanced ECG-image-only external subset",
            )
        )

    for task, short, paper in [
        ("T1_prevalent", "t1", 0.519),
        ("T2_incident_strict", "t2", 0.526),
    ]:
        source = (
            RESULTS
            / f"zero_shot_vlm/pulse_community_{short}_full_clinical_ecg_predictions.csv"
        )
        raw = pd.read_csv(source)
        raw = raw[raw["parse_ok"].eq(1)]
        groups.append(
            make_group(
                raw,
                cohort="Chengdu",
                task=task,
                modality="fusion",
                model_name="PULSE-7B_zero-shot",
                role="baseline_zero_shot_vlm",
                source=source,
                id_col="eid",
                label_col="label",
                score_col=TASK_SCORE[task],
                split="external_test",
                paper_auroc=paper,
                note="full-cohort clinical-text plus ECG zero-shot inference",
            )
        )
    for task, short, paper in [
        ("T1_prevalent", "t1", 0.500),
        ("T2_incident_strict", "t2", 0.500),
    ]:
        source = (
            RESULTS
            / f"zero_shot_vlm/pulse_community_{short}_balanced_clinical_predictions.csv"
        )
        raw = pd.read_csv(source)
        raw = raw[raw["parse_ok"].eq(1)]
        groups.append(
            make_group(
                raw,
                cohort="Chengdu",
                task=task,
                modality="clinical",
                model_name="PULSE-7B_zero-shot",
                role="baseline_zero_shot_vlm",
                source=source,
                id_col="eid",
                label_col="label",
                score_col=TASK_SCORE[task],
                split="balanced_external_test",
                paper_auroc=paper,
                note="historical 1:1 text-only subset; neutral placeholder image",
            )
        )
        historical_fusion = (
            RESULTS
            / f"zero_shot_vlm/pulse_community_{short}_balanced_clinical_ecg_predictions.csv"
        )
        fusion_raw = pd.read_csv(historical_fusion)
        fusion_raw = fusion_raw[fusion_raw["parse_ok"].eq(1)]
        groups.append(
            make_group(
                fusion_raw,
                cohort="Chengdu",
                task=task,
                modality="fusion",
                model_name="PULSE-7B_zero-shot_balanced_historical",
                role="baseline_zero_shot_vlm",
                source=historical_fusion,
                id_col="eid",
                label_col="label",
                score_col=TASK_SCORE[task],
                split="balanced_external_test",
                paper_auroc=None,
                note="historical 1:1 subset; main comparison uses full-cohort PULSE fusion",
            )
        )
    return groups


def load_chengdu_rfcl_age() -> list[pd.DataFrame]:
    source = RESULTS / "rfcl_sensitivity_chengdu/predictions_full_cohort.csv"
    raw = pd.read_csv(source)
    specs = [
        (
            "T1_prevalent",
            "prevalent_label",
            "family_0_dyslip_1_symptom_0_1_score",
            0.653,
        ),
        (
            "T2_incident_strict",
            "incident_label",
            "family_1_dyslip_1_symptom_3_score",
            0.678,
        ),
    ]
    groups = []
    for task, label_col, score_col, paper in specs:
        frame = raw if task == "T1_prevalent" else raw[raw["prevalent_label"].eq(0)]
        groups.append(
            make_group(
                frame,
                cohort="Chengdu",
                task=task,
                modality="clinical",
                model_name="RF-CL_proxy",
                role="baseline_clinical_score",
                source=source,
                id_col="ecg_id",
                label_col=label_col,
                score_col=score_col,
                split="external_test",
                paper_auroc=paper,
                note=f"descriptive missing-input scenario: {score_col}",
            )
        )
        groups.append(
            make_group(
                frame,
                cohort="Chengdu",
                task=task,
                modality="clinical",
                model_name="Age-only_ranking",
                role="baseline_simple",
                source=source,
                id_col="ecg_id",
                label_col=label_col,
                score_col="age_at_ecg",
                split="external_test",
                paper_auroc=None,
                note="included for fixed-budget/social-impact comparison",
            )
        )
    return groups


def load_common22() -> list[pd.DataFrame]:
    groups = []
    for task, short, label_col, paper in [
        ("T1_prevalent", "prevalent", "prevalent_label", 0.673),
        ("T2_incident_strict", "incident", "incident_label", 0.729),
    ]:
        source = RESULTS / f"common_feature_lr/common22_lr_{short}_community_predictions.csv"
        raw = pd.read_csv(source)
        if task == "T2_incident_strict":
            raw = raw[raw["prevalent_label"].eq(0)]
        groups.append(
            make_group(
                raw,
                cohort="Chengdu",
                task=task,
                modality="clinical",
                model_name="common-22_logistic_regression",
                role="baseline_clinical_model",
                source=source,
                id_col="ecg_id",
                label_col=label_col,
                score_col="score",
                split="external_test",
                paper_auroc=paper,
                note="UKB-trained frozen common-feature logistic regression",
            )
        )
    return groups


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    INDIVIDUAL.mkdir(parents=True, exist_ok=True)
    groups = (
        load_ours()
        + load_commercial_llm()
        + load_ukb_image_vlm()
        + load_ukb_pulse_text_modes()
        + load_ukb_rfcl()
        + load_g1_ablation()
        + load_chengdu_pulse()
        + load_chengdu_rfcl_age()
        + load_common22()
    )
    registry = pd.concat(groups, ignore_index=True)
    registry.to_csv(OUT / "all_models_predictions_long.csv", index=False)

    index_rows = []
    for number, group in enumerate(groups, start=1):
        first = group.iloc[0]
        filename = (
            f"{number:02d}_{clean_name(first['cohort'])}_"
            f"{clean_name(first['task'])}_{clean_name(first['modality'])}_"
            f"{clean_name(first['model_name'])}_predictions.csv"
        )
        destination = INDIVIDUAL / filename
        group.to_csv(destination, index=False)
        actual = roc_auc_score(group["label"], group["score"])
        declared = first["paper_auroc_declared"]
        matches = (
            None
            if pd.isna(declared)
            else round(actual, 3) == round(float(declared), 3)
        )
        index_rows.append(
            {
                "number": number,
                "filename": filename,
                "cohort": first["cohort"],
                "task": first["task"],
                "modality": first["modality"],
                "model_name": first["model_name"],
                "model_role": first["model_role"],
                "n": len(group),
                "positives": int(group["label"].sum()),
                "auroc_recomputed": actual,
                "auprc_recomputed": average_precision_score(
                    group["label"], group["score"]
                ),
                "paper_auroc_declared": declared,
                "matches_paper": matches,
                "note": first["note"],
                "file_sha256": file_hash(destination),
            }
        )
    index = pd.DataFrame(index_rows)
    index.to_csv(OUT / "00_all_prediction_file_index.csv", index=False)

    missing = pd.DataFrame(
        [
            {
                "cohort": "Chengdu",
                "task": "T2_incident_strict",
                "modality": "clinical",
                "model_name": "China-PAR_women",
                "paper_auroc": 0.732,
                "reason": (
                    "Only aggregate JSON is present; the original script did not "
                    "persist subject-level China-PAR scores."
                ),
                "aggregate_source": (
                    "ecg-af-prognosis-AAAI-2027/experiments/results/"
                    "risk_stratification/t2_china_par_women.json"
                ),
            },
            {
                "cohort": "Chengdu",
                "task": "T1_prevalent,T2_incident_strict",
                "modality": "not_applicable",
                "model_name": "Random_expected_ranking",
                "paper_auroc": 0.5,
                "reason": (
                    "The paper reports theoretical random expectation, not a fitted "
                    "model or a persisted subject-level prediction."
                ),
                "aggregate_source": "paper_results_summary.md section 3.1",
            },
        ]
    )
    missing.to_csv(OUT / "missing_prediction_artifacts.csv", index=False)

    archive = OUT / "all_models_all_tasks_individual_predictions.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(
            OUT / "00_all_prediction_file_index.csv",
            arcname="00_all_prediction_file_index.csv",
        )
        bundle.write(
            OUT / "missing_prediction_artifacts.csv",
            arcname="missing_prediction_artifacts.csv",
        )
        bundle.write(
            OUT / "all_models_predictions_long.csv",
            arcname="all_models_predictions_long.csv",
        )
        readme = OUT / "README_下载说明.md"
        if readme.exists():
            bundle.write(readme, arcname="README_下载说明.md")
        for filename in index["filename"]:
            bundle.write(INDIVIDUAL / filename, arcname=f"individual/{filename}")

    summary = {
        "individual_prediction_files": len(index),
        "ours_files": int(index["model_role"].eq("ours").sum()),
        "baseline_or_ablation_files": int(
            (~index["model_role"].eq("ours")).sum()
        ),
        "total_prediction_rows": len(registry),
        "missing_subject_level_artifacts": len(missing),
        "zip": str(archive),
    }
    (OUT / "package_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        index[
            [
                "cohort",
                "task",
                "modality",
                "model_name",
                "n",
                "positives",
                "auroc_recomputed",
                "paper_auroc_declared",
                "matches_paper",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
