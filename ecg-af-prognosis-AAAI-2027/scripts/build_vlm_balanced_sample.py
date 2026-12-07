#!/usr/bin/env python3
"""Create a deterministic 1:1 case-control sample for three IHD tasks."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/baseline_cache/ukb_style4"
OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/data"
T1 = ROOT / "Ecg_image_ECDD_results/task1_prevalent/IHD/clinical/predictions.csv"
T2 = ROOT / "ecg-image-modeling/outputs/manifests/clinical_ecg_matched_manifest.csv"
T3 = ROOT / "Ecg_image_ECDD_results/task3_prognosis/IHD_Death/clinical/predictions.csv"


def image_index() -> pd.DataFrame:
    rows = []
    for path in sorted(IMAGE_DIR.glob("*.jpg")):
        match = re.match(r"(\d+)_", path.name)
        if match:
            rows.append({"eid": int(match.group(1)), "image": str(path.resolve())})
    return pd.DataFrame(rows).drop_duplicates("eid")


def draw(frame: pd.DataFrame, task: str, target_cases: int, seed: int) -> pd.DataFrame:
    frame = frame.drop_duplicates("eid").copy()
    cases = frame[frame["label"].eq(1)].sort_values("eid")
    controls = frame[frame["label"].eq(0)].sort_values("eid")
    n = min(target_cases, len(cases), len(controls))
    rng = np.random.default_rng(seed)
    case_idx = rng.choice(len(cases), size=n, replace=False)
    control_idx = rng.choice(len(controls), size=n, replace=False)
    sample = pd.concat([cases.iloc[case_idx], controls.iloc[control_idx]], ignore_index=True)
    sample["task"] = task
    sample["sampling_seed"] = seed
    return sample.sort_values(["label", "eid"], ascending=[False, True])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--t1-cases", type=int, default=200)
    parser.add_argument("--t2-cases", type=int, default=100)
    parser.add_argument("--t3-cases", type=int, default=999999, help="Default keeps all available T3 cases")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    images = image_index()
    t1 = pd.read_csv(T1, usecols=["eid", "IHD_prevalent_label"]).rename(
        columns={"IHD_prevalent_label": "label"}
    )
    t2 = pd.read_csv(T2, usecols=["eid", "split", "IHD_5y", "eligible_IHD_5y"])
    t2 = t2[t2["split"].eq("test") & t2["eligible_IHD_5y"].eq(True)].rename(
        columns={"IHD_5y": "label"}
    )[["eid", "label"]]
    t3 = pd.read_csv(T3, usecols=["eid", "death_5y_label"]).rename(
        columns={"death_5y_label": "label"}
    )

    eligible = {
        "T1_prevalent": t1.merge(images, on="eid", how="inner"),
        "T2_incident_strict": t2.merge(images, on="eid", how="inner"),
        "T3_IHD_death_5y": t3.merge(images, on="eid", how="inner"),
    }
    samples = [
        draw(eligible["T1_prevalent"], "T1_prevalent", args.t1_cases, args.seed + 1),
        draw(eligible["T2_incident_strict"], "T2_incident_strict", args.t2_cases, args.seed + 2),
        draw(eligible["T3_IHD_death_5y"], "T3_IHD_death_5y", args.t3_cases, args.seed + 3),
    ]
    long = pd.concat(samples, ignore_index=True)
    union = long[["eid", "image"]].drop_duplicates("eid").sort_values("eid")
    summary = {
        "protocol": {
            "sampling": "deterministic 1:1 case-control within image-available fixed style-4 cohort",
            "seed": args.seed,
            "model_outputs_used_for_sampling": False,
            "auprc_and_calibration_transportable_to_cohort": False,
        },
        "image_available_union_n": int(len(images)),
        "inference_union_n": int(len(union)),
        "tasks": {},
    }
    for task, frame in eligible.items():
        selected = long[long["task"].eq(task)]
        summary["tasks"][task] = {
            "eligible_image_available_n": int(len(frame)),
            "eligible_positives": int(frame["label"].sum()),
            "sample_n": int(len(selected)),
            "sample_positives": int(selected["label"].sum()),
            "sample_negatives": int((selected["label"] == 0).sum()),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.out_dir / "vlm_balanced_three_task_sample_long.csv", index=False)
    union.to_csv(args.out_dir / "vlm_balanced_three_task_sample_union.csv", index=False)
    (args.out_dir / "vlm_balanced_three_task_sample_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
