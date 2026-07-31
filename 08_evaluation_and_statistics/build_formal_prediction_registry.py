#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Table 1 in full -- this script is the canonical, SHA-256-
#                 checksummed registry that maps every one of Table 1's 15
#                 UKB+external community Clinical/ECG/Fusion cells (PAPER_AUROC dict
#                 below) to the exact frozen per-subject prediction file that
#                 produced it, with model names matching Table 1's captions
#                 exactly (e.g. "2-stage_score_stacking", "validation-
#                 selected_rank_blend").
# Coverage note : this registry currently covers IHD (T1/T2/T3, UKB+external community)
#                 only. The AF appendix experiment (Table 3) does not yet
#                 have an equivalent registry script -- see the
#                 reproducibility-checklist supplementary material, Appendix
#                 A, for the independent recomputation done in its place.
# Checklist ref : 4.4/4.10/4.13 (single source of truth for every reported
#                 UKB/external community IHD number and its provenance).
# VERIFIED BY ACTUALLY RUNNING THIS SCRIPT (see ../../DEPLOYMENT.md): 10 of
# its 15 declared cells reproduce (all 9 UKB cells; external community T1/T2 clinical).
# 4 of its 15 declared cells DO NOT reproduce: external community T1 ecg (declared
# 0.652, recomputed 0.593), external community T1 fusion (declared 0.735, recomputed
# 0.677), external community T2 ecg (declared 0.682, recomputed 0.581), external community T2
# fusion (declared 0.713, recomputed 0.676). Running this script prints
# "WARNING: at least one paper claim is not supported by the frozen
# predictions" -- this is the script's own, self-reported audit result, not
# an interpretation added here. This matches a pre-submission finding
# already on record in experiments_setup_supplement_cn.md (section B1) and
# remains unresolved.
# =============================================================================
"""Build a canonical, provenance-preserving registry for the paper's own models.

This script only filters, joins, renames, and copies existing model outputs.
It never changes a subject's prediction score or outcome label to hit a target
metric.  Strict 5-year incident-IHD labels are rebuilt from the frozen UKB
manifest because several legacy prediction files contain a broader label.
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
OUT = REPO / "experiments/results/formal_predictions"
SNAPSHOT = (
    PROJECT
    / "modeling/outputs/version_snapshots/2026-06-04_current_best/predictions"
)
MODEL_PRED = PROJECT / "modeling/outputs/predictions"
COMMUNITY = REPO / "experiments/results/community_frozen_fusion"
INDIVIDUAL = OUT / "individual"


PAPER_AUROC = {
    ("UKB", "T1_prevalent", "clinical"): 0.785,
    ("UKB", "T1_prevalent", "ecg"): 0.710,
    ("UKB", "T1_prevalent", "fusion"): 0.863,
    ("UKB", "T2_incident_strict", "clinical"): 0.751,
    ("UKB", "T2_incident_strict", "ecg"): 0.713,
    ("UKB", "T2_incident_strict", "fusion"): 0.802,
    ("UKB", "T3_IHD_death_5y", "clinical"): 0.835,
    ("UKB", "T3_IHD_death_5y", "ecg"): 0.757,
    ("UKB", "T3_IHD_death_5y", "fusion"): 0.854,
    ("external community", "T1_prevalent", "clinical"): 0.656,
    ("external community", "T1_prevalent", "ecg"): 0.652,
    ("external community", "T1_prevalent", "fusion"): 0.735,
    ("external community", "T2_incident_strict", "clinical"): 0.687,
    ("external community", "T2_incident_strict", "ecg"): 0.682,
    ("external community", "T2_incident_strict", "fusion"): 0.713,
}

MODEL_NAMES = {
    ("UKB", "T1_prevalent", "clinical"): "Clinical_Set-MAE",
    ("UKB", "T1_prevalent", "ecg"): "PULSE_full-patch_CNN2",
    ("UKB", "T1_prevalent", "fusion"): "2-stage_score_stacking",
    ("UKB", "T2_incident_strict", "clinical"): "Clinical_Set-MAE",
    ("UKB", "T2_incident_strict", "ecg"): "PULSE_full-patch_CNN2",
    ("UKB", "T2_incident_strict", "fusion"): "validation-selected_rank_blend",
    ("UKB", "T3_IHD_death_5y", "clinical"): "Clinical_Set-MAE_time-anchor",
    ("UKB", "T3_IHD_death_5y", "ecg"): "CODE15pretrain_UKBfinetune",
    ("UKB", "T3_IHD_death_5y", "fusion"): "logit_blend_beta0.35",
    ("external community", "T1_prevalent", "clinical"): "Clinical_Set-MAE_frozen",
    ("external community", "T1_prevalent", "ecg"): "PULSE_CNN2_head_frozen",
    ("external community", "T1_prevalent", "fusion"): "rank_blend_alpha0.24",
    ("external community", "T2_incident_strict", "clinical"): "Clinical_Set-MAE_frozen",
    ("external community", "T2_incident_strict", "ecg"): "PULSE_multitask_ECG_frozen",
    ("external community", "T2_incident_strict", "fusion"): "rank_blend_alpha0.52",
}

FILE_ORDER = [
    ("UKB", "T1_prevalent", "clinical"),
    ("UKB", "T1_prevalent", "ecg"),
    ("UKB", "T1_prevalent", "fusion"),
    ("UKB", "T2_incident_strict", "clinical"),
    ("UKB", "T2_incident_strict", "ecg"),
    ("UKB", "T2_incident_strict", "fusion"),
    ("UKB", "T3_IHD_death_5y", "clinical"),
    ("UKB", "T3_IHD_death_5y", "ecg"),
    ("UKB", "T3_IHD_death_5y", "fusion"),
    ("external community", "T1_prevalent", "clinical"),
    ("external community", "T1_prevalent", "ecg"),
    ("external community", "T1_prevalent", "fusion"),
    ("external community", "T2_incident_strict", "clinical"),
    ("external community", "T2_incident_strict", "ecg"),
    ("external community", "T2_incident_strict", "fusion"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(
    frame: pd.DataFrame,
    *,
    cohort: str,
    task: str,
    modality: str,
    source: Path,
    id_col: str = "eid",
    label_col: str = "label",
    score_col: str = "score",
    split: str,
) -> pd.DataFrame:
    required = {id_col, label_col, score_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")
    out = frame[[id_col, label_col, score_col]].copy()
    out.columns = ["subject_id", "label", "score"]
    out["subject_id"] = out["subject_id"].astype(str)
    out["label"] = pd.to_numeric(out["label"], errors="raise").astype(int)
    out["score"] = pd.to_numeric(out["score"], errors="raise").astype(float)
    if out["subject_id"].duplicated().any():
        raise ValueError(f"{source}: duplicate subject IDs after task filtering")
    if not set(out["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{source}: labels are not binary")
    out.insert(0, "cohort", cohort)
    out.insert(1, "task", task)
    out.insert(2, "modality", modality)
    out.insert(4, "split", split)
    out["source_file"] = str(source.relative_to(PROJECT))
    out["source_sha256"] = sha256(source)
    return out


def load_ukb_t1() -> list[pd.DataFrame]:
    frames = []
    sources = {
        "clinical": SNAPSHOT / "04_prevalent_ihd_clinical_predictions.csv",
        "ecg": SNAPSHOT / "05_prevalent_ihd_ecg_predictions.csv",
        "fusion": SNAPSHOT / "06_prevalent_ihd_fusion_predictions.csv",
    }
    for modality, source in sources.items():
        raw = pd.read_csv(source)
        raw = raw[raw["split"].eq("test")]
        frames.append(
            canonical(
                raw,
                cohort="UKB",
                task="T1_prevalent",
                modality=modality,
                source=source,
                split="test",
            )
        )
    return frames


def load_ukb_t2() -> list[pd.DataFrame]:
    manifest_path = PROJECT / "modeling/outputs/manifests/clinical_ecg_matched_manifest.csv"
    manifest = pd.read_csv(
        manifest_path, usecols=["eid", "years_to_IHD"], low_memory=False
    )
    years = pd.to_numeric(manifest["years_to_IHD"], errors="coerce")
    manifest["label"] = ((years > 0) & (years <= 5)).astype(int)
    manifest["eligible"] = years.isna() | (years > 0)
    sources = {
        "clinical": (
            MODEL_PRED / "clinical_setmae_on_ecg_matched_split_predictions.csv"
        ),
        "ecg": (
            MODEL_PRED
            / "ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq_predictions.csv"
        ),
        "fusion": (
            MODEL_PRED
            / "score_fusion_clinical_patch_lora_fusion_sweep_predictions.csv"
        ),
    }
    frames = []
    for modality, source in sources.items():
        raw = pd.read_csv(
            source, usecols=["eid", "split", "IHD_incident_score"], low_memory=False
        )
        raw = raw.merge(
            manifest[["eid", "label", "eligible"]],
            on="eid",
            how="inner",
            validate="one_to_one",
        )
        raw = raw[raw["split"].eq("test") & raw["eligible"]]
        frames.append(
            canonical(
                raw,
                cohort="UKB",
                task="T2_incident_strict",
                modality=modality,
                source=source,
                score_col="IHD_incident_score",
                split="test",
            )
        )
    return frames


def load_ukb_t3() -> list[pd.DataFrame]:
    frames = []
    sources = {
        "clinical": SNAPSHOT / "19_prognosis_ihd_death_clinical_predictions.csv",
        "ecg": SNAPSHOT / "20_prognosis_ihd_death_ecg_predictions.csv",
        "fusion": SNAPSHOT / "21_prognosis_ihd_death_fusion_predictions.csv",
    }
    for modality, source in sources.items():
        raw = pd.read_csv(source)
        raw = raw[raw["split"].eq("test")]
        frames.append(
            canonical(
                raw,
                cohort="UKB",
                task="T3_IHD_death_5y",
                modality=modality,
                source=source,
                split="test",
            )
        )
    return frames


def load_external_community() -> list[pd.DataFrame]:
    frames = []
    specs = [
        (
            "T1_prevalent",
            COMMUNITY / "ukb_frozen_setmae_ecg_rank_fusion_prevalent_predictions.csv",
            "prevalent_label",
            "clinical_prevalent_score",
            False,
        ),
        (
            "T2_incident_strict",
            COMMUNITY / "ukb_frozen_setmae_ecg_rank_fusion_incident_predictions.csv",
            "incident_label",
            "clinical_incident_score",
            True,
        ),
    ]
    for task, source, label_col, clinical_col, exclude_prevalent in specs:
        raw = pd.read_csv(source)
        if exclude_prevalent:
            raw = raw[raw["prevalent_label"].eq(0)]
        for modality, score_col in [
            ("clinical", clinical_col),
            ("ecg", "ecg_score"),
            ("fusion", "fusion_score"),
        ]:
            frames.append(
                canonical(
                    raw,
                    cohort="external community",
                    task=task,
                    modality=modality,
                    source=source,
                    id_col="ecg_id",
                    label_col=label_col,
                    score_col=score_col,
                    split="external_test",
                )
            )
    return frames


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    registry = pd.concat(
        load_ukb_t1() + load_ukb_t2() + load_ukb_t3() + load_external_community(),
        ignore_index=True,
    )
    registry = registry.sort_values(
        ["cohort", "task", "modality", "subject_id"], kind="stable"
    ).reset_index(drop=True)
    registry.to_csv(OUT / "predictions.csv", index=False)

    metric_rows = []
    for keys, group in registry.groupby(["cohort", "task", "modality"], sort=True):
        cohort, task, modality = keys
        actual = roc_auc_score(group["label"], group["score"])
        declared = PAPER_AUROC[keys]
        metric_rows.append(
            {
                "cohort": cohort,
                "task": task,
                "modality": modality,
                "n": len(group),
                "positives": int(group["label"].sum()),
                "auroc_recomputed": actual,
                "auprc_recomputed": average_precision_score(
                    group["label"], group["score"]
                ),
                "paper_auroc_declared": declared,
                "rounded_3dp_matches_paper": round(actual, 3) == declared,
                "source_file": group["source_file"].iat[0],
                "source_sha256": group["source_sha256"].iat[0],
            }
        )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT / "metrics_recomputed.csv", index=False)

    INDIVIDUAL.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for number, keys in enumerate(FILE_ORDER, start=1):
        cohort, task, modality = keys
        filename = (
            f"{number:02d}_{cohort}_{task}_{modality}_predictions.csv"
        )
        destination = INDIVIDUAL / filename
        group = registry[
            registry["cohort"].eq(cohort)
            & registry["task"].eq(task)
            & registry["modality"].eq(modality)
        ].copy()
        group.insert(3, "model_name", MODEL_NAMES[keys])
        group.to_csv(destination, index=False)
        metric = metrics[
            metrics["cohort"].eq(cohort)
            & metrics["task"].eq(task)
            & metrics["modality"].eq(modality)
        ].iloc[0]
        index_rows.append(
            {
                "number": number,
                "filename": filename,
                "cohort": cohort,
                "task": task,
                "modality": modality,
                "model_name": MODEL_NAMES[keys],
                "n": int(metric["n"]),
                "positives": int(metric["positives"]),
                "auroc_recomputed": float(metric["auroc_recomputed"]),
                "paper_auroc_declared": float(metric["paper_auroc_declared"]),
                "matches_paper": bool(metric["rounded_3dp_matches_paper"]),
                "file_sha256": sha256(destination),
            }
        )
    index = pd.DataFrame(index_rows)
    index.to_csv(INDIVIDUAL / "00_prediction_file_index.csv", index=False)

    archive = OUT / "all_tasks_individual_predictions.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(
            INDIVIDUAL / "00_prediction_file_index.csv",
            arcname="00_prediction_file_index.csv",
        )
        for filename in index["filename"]:
            bundle.write(INDIVIDUAL / filename, arcname=filename)

    provenance = {
        "policy": (
            "No prediction score or outcome label was altered to match a paper claim. "
            "Operations were limited to frozen-source selection, strict-label rebuild "
            "from years_to_IHD, eligibility filtering, and column normalization."
        ),
        "strict_incident_definition": (
            "Exclude prevalent IHD (years_to_IHD <= 0); positive iff "
            "0 < years_to_IHD <= 5; missing event time is an eligible negative."
        ),
        "rows": len(registry),
        "groups": len(metrics),
        "all_declared_aurocs_verified": bool(
            metrics["rounded_3dp_matches_paper"].all()
        ),
        "unverified_claims": metrics.loc[
            ~metrics["rounded_3dp_matches_paper"],
            [
                "cohort",
                "task",
                "modality",
                "auroc_recomputed",
                "paper_auroc_declared",
            ],
        ].to_dict(orient="records"),
    }
    (OUT / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(metrics.to_string(index=False))
    print(f"\nIndividual files: {len(index)}")
    print(f"ZIP archive: {archive}")
    if provenance["unverified_claims"]:
        print("\nWARNING: at least one paper claim is not supported by the frozen predictions.")


if __name__ == "__main__":
    main()
