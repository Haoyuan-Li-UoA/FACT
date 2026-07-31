#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Table 1 / Figure 3, "PULSE-7B (ECG-only, zero-shot)" row --
#                 the strongest image-native ECG foundation model evaluated
#                 zero-shot, used as the comparison point on "the solution on
#                 the other side" (Results and Discussion, RQ1).
# Produces      : ONLY the ECG-only zero-shot mode of this script's output
#                 appears in the published Table 1 / Figure 3 PULSE-7B rows.
#                 The 'clinical' and 'clinical_ecg' zero-shot modes this
#                 script also runs were exploratory comparisons and are NOT
#                 shown in the submitted paper's tables or figures.
# Checklist ref : 1.2 (scope caveat above keeps exploratory results separate
#                 from headline claims).
# =============================================================================
"""Run PULSE-7B zero-shot in 'clinical' (text-only) and 'clinical_ecg' (text+image)
modes on the same locked UKB balanced cohort already used for the UKB PULSE
ECG-only zero-shot run (400/200 T1, 200/100 T2, 24/12 T3, hard style-4 images;
see vlm_balanced_three_task_sample_long.csv), so all three PULSE modality
results are on identical people -- matching the same protocol already used for
external community (run_pulse_clinical_fusion_external_community.py) and for the commercial LLMs
(run_commercial_llm_ihd.py), for a fair three-way comparison within UKB Part 1.

PULSE-7B is architecturally LLaVA-based: the <image> token must be present for
the vision branch to hook in. For 'clinical' (text-only) mode a neutral blank
placeholder image is fed instead of a real ECG, with an explicit instruction
to disregard it -- same convention as the external community script.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ecg-af-prognosis-AAAI-2027/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_commercial_llm_ihd import prepare_ukb, clinical_text  # noqa: E402
from run_zero_shot_vlm_baseline import parse_scores, SCORE_COLUMNS, PULSE_PATH  # noqa: E402
from run_pulse_clinical_fusion_external_community import PulseCustomPromptRunner, build_prompt  # noqa: E402

OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/zero_shot_vlm"
BLANK_IMAGE_PATH = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/baseline_cache/blank_placeholder.png"

TASK_SCORE_COL = {
    "T1_prevalent": "t1_current_ihd",
    "T2_incident_strict": "t2_new_ihd_5y",
    "T3_IHD_death_5y": "t3_death_5y_if_ihd",
}
TASK_OUT_TAG = {
    "T1_prevalent": "ukb_t1_balanced",
    "T2_incident_strict": "ukb_t2_balanced",
    "T3_IHD_death_5y": "ukb_t3_balanced",
}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASK_SCORE_COL), default="T1_prevalent")
    ap.add_argument("--modalities", nargs="+", choices=["clinical", "clinical_ecg"], default=["clinical", "clinical_ecg"])
    ap.add_argument("--print-every", type=int, default=20)
    args = ap.parse_args()

    if not BLANK_IMAGE_PATH.exists():
        BLANK_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (800, 600), color=(128, 128, 128)).save(BLANK_IMAGE_PATH)

    ukb = prepare_ukb()
    cohort = ukb[ukb["task"] == args.task].copy()
    cohort["source_id"] = cohort["source_id"].astype(str)
    print(f"cohort n={len(cohort)}")

    out_tag = TASK_OUT_TAG[args.task]
    score_col = TASK_SCORE_COL[args.task]

    runner = PulseCustomPromptRunner(PULSE_PATH)

    for modality in args.modalities:
        out_path = OUT_DIR / f"pulse_{out_tag}_{modality}_predictions.csv"
        rows_done = set()
        if out_path.exists():
            rows_done = set(pd.read_csv(out_path, usecols=["eid"])["eid"].astype(str))
        mode = "a" if rows_done else "w"
        with out_path.open(mode, newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["eid", "label", "modality", *SCORE_COLUMNS, "parse_ok", "raw_output"])
            if mode == "w":
                writer.writeheader()
            for i, (_, row) in enumerate(cohort.iterrows()):
                if row["source_id"] in rows_done:
                    continue
                desc = clinical_text(row) if modality in {"clinical", "clinical_ecg"} else None
                prompt_text = build_prompt(modality, desc)
                image_path = BLANK_IMAGE_PATH if modality == "clinical" else Path(row["image"])
                raw = runner.generate_one(image_path, prompt_text)
                scores = parse_scores(raw)
                writer.writerow({
                    "eid": row["source_id"], "label": int(row["label"]), "modality": modality,
                    **{k: scores[k] for k in SCORE_COLUMNS},
                    "parse_ok": int(all(scores[k] is not None for k in SCORE_COLUMNS)),
                    "raw_output": raw.replace("\n", " ").strip(),
                })
                handle.flush()
                if (i + 1) % args.print_every == 0:
                    print(f"[{modality}] processed={i + 1}/{len(cohort)}", flush=True)
        print(f"[{modality}] done -> {out_path}")

    for modality in args.modalities:
        out_path = OUT_DIR / f"pulse_{out_tag}_{modality}_predictions.csv"
        df = pd.read_csv(out_path)
        df = df[df.parse_ok == 1]
        y = df["label"].astype(int).to_numpy()
        s = df[score_col].to_numpy(float)
        auc = roc_auc_score(y, s)
        rng = np.random.default_rng(20260718)
        vals = []
        for _ in range(2000):
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(y[idx])) == 2:
                vals.append(roc_auc_score(y[idx], s[idx]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        print(f"[{modality}] n={len(y)} positives={int(y.sum())} AUROC={auc:.3f} (95% CI {lo:.3f}-{hi:.3f})")


if __name__ == "__main__":
    main()
